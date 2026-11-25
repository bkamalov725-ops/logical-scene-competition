"""Frozen ImageNet ResNet-50 + tail LoRA + learned contour and geometry heads."""

from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

from cnn_vision import CLASSES, _augment, _geometry, _pixels
from fast_instance_vision import FastInstanceVision
from hard_views import isolate_objects, occlude_objects
from packed_resnet import read_state


class LoRAConv1x1(nn.Module):
    """W(x) + alpha/r B(A(x)); the original convolution remains frozen."""

    def __init__(self, original, rank=8, alpha=16):
        super().__init__()
        if original.kernel_size != (1, 1) or original.groups != 1:
            raise ValueError("Only dense 1x1 convolutions are adapted")
        self.base = original.requires_grad_(False)
        self.down = nn.Conv2d(original.in_channels, rank, 1, stride=original.stride, bias=False)
        self.up = nn.Conv2d(rank, original.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=np.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.multiplier = alpha / rank

    def forward(self, pixels):
        return self.base(pixels) + self.multiplier * self.up(self.down(pixels))


def add_lora(module, rank, alpha):
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d) and child.kernel_size == (1, 1):
            setattr(module, name, LoRAConv1x1(child, rank, alpha))
            count += 1
        else:
            count += add_lora(child, rank, alpha)
    return count


class _Front(nn.Module):
    def __init__(self, layers, side):
        super().__init__()
        self.layers = layers
        self.side = side
        self.register_buffer("mean", torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std", torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self, pixels):
        rgb = F.interpolate((pixels[:,:3]+1)/2, size=(self.side,self.side),
                            mode="bilinear", align_corners=False)
        return self.layers((rgb-self.mean)/self.std)


class _Tail(nn.Module):
    def __init__(self, backbone, center, scale):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("center", torch.as_tensor(center,dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale,dtype=torch.float32))
        sobel = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32)/8
        self.register_buffer("sobel",torch.stack((sobel,sobel.T))[:,None])
        self.contours = nn.Sequential(
            nn.Conv2d(4,16,3,padding=1),nn.GroupNorm(4,16),nn.GELU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.GroupNorm(4,32),nn.GELU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.GroupNorm(4,64),nn.GELU(),
            nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(2048+256+8,128),nn.GELU(),nn.Dropout(.10),nn.Linear(128,7))

    def train(self, mode=True):
        super().train(mode)
        # Frozen ImageNet statistics must not drift on small object patches.
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def forward(self, features, pixels, geometry):
        rgb_features = self.backbone(features).mean((-2,-1))
        gray = pixels[:,:3].mean(1,keepdim=True)
        edges = F.conv2d(gray,self.sobel,padding=1).clamp(-1,1)
        mask = (pixels[:,3:4]>.5).to(pixels.dtype)
        support, distance = mask, torch.zeros_like(mask)
        for _ in range(6):
            support = 1-F.max_pool2d(F.pad(1-support,(1,1,1,1),value=1),3,stride=1)
            distance = distance+support/6
        contours = self.contours(torch.cat((mask,edges,distance),1))
        normalized = ((geometry-self.center)/self.scale).clamp(-5,5)
        return self.head(torch.cat((rgb_features,contours,normalized),1))


class ResNet50LoRA(nn.Module):
    def __init__(self, weight_path, center, scale, rank=8, alpha=16, side=64):
        super().__init__()
        base = resnet50(weights=None)
        state, self.provenance = read_state(weight_path)
        missing, unexpected = base.load_state_dict(state,strict=False)
        if set(missing)!={"fc.weight","fc.bias"} or unexpected:
            raise ValueError(f"Incomplete ImageNet state: {missing}, {unexpected}")
        base.requires_grad_(False)
        self.front = _Front(nn.Sequential(base.conv1,base.bn1,base.relu,base.maxpool,
                                         base.layer1,base.layer2,base.layer3),side)
        self.adapters = add_lora(base.layer4,rank,alpha)
        self.tail = _Tail(base.layer4,center,scale)

    def train(self, mode=True):
        super().train(mode)
        self.front.eval()
        return self

    def forward(self,pixels,geometry):
        with torch.no_grad():
            features = self.front(pixels)
        return self.tail(features,pixels,geometry)


class LoraSceneVision(FastInstanceVision):
    def __init__(self, pretrained_path, lora_epochs=18, lora_rank=8, lora_alpha=16,
                 lora_lr=.001, lora_side=64, **kwargs):
        self.pretrained_path = pretrained_path
        self.lora_epochs,self.lora_rank,self.lora_alpha = lora_epochs,lora_rank,lora_alpha
        self.lora_lr,self.lora_side = lora_lr,lora_side
        self.lora_report = {}
        super().__init__(cnn_contact=True,partial_objects=False,cnn_mix=.55,
                         cnn_batch_size=256,**kwargs)

    def _train_cnn(self):
        items = [p for group in self.training_proposals.values() for p in group
                 if id(p) in self._labels and p.patch is not None]
        if len(items)<20:
            raise ValueError("At least 20 caption-supervised object crops are required")
        started = perf_counter()
        seed = self.seed
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if self.device.type=="cuda":
            torch.cuda.manual_seed_all(seed)
        generator = torch.Generator(device=self.device).manual_seed(seed+918)
        source = torch.from_numpy(np.stack([p.patch for p in items]))
        geometry = np.asarray([_geometry(p) for p in items],dtype=np.float32)
        labels = np.full((len(items),3),-1,dtype=np.int64)
        weights = np.zeros((len(items),3),dtype=np.float32)
        for i,p in enumerate(items):
            for j,(field,values) in enumerate(CLASSES.items()):
                if field in self._labels[id(p)]:
                    name,weight = self._labels[id(p)][field]
                    labels[i,j],weights[i,j] = values.index(name),weight
        self.cnn_fields = {field for j,field in enumerate(CLASSES) if (labels[:,j]>=0).any()}
        model = ResNet50LoRA(self.pretrained_path,geometry.mean(0),geometry.std(0).clip(.04),
                            self.lora_rank,self.lora_alpha,self.lora_side).to(self.device)
        amp = self.device.type=="cuda"
        multi = amp and torch.cuda.device_count()>1
        devices = [self.device.index or 0]+[i for i in range(torch.cuda.device_count()) if i!=(self.device.index or 0)]
        front = nn.DataParallel(model.front,device_ids=devices[:2]) if multi else model.front
        front.eval()
        pixel_bank,feature_bank,index_bank,weight_bank = [],[],[],[]
        color = np.array([max(p.detection.color,key=p.detection.color.get) for p in items])
        by_color = {c:np.where(color==c)[0] for c in sorted(set(color))}
        counts = dict(original=len(items),augmented=0,contact=0,isolated=0,occluded=0,same_color_occluders=0)

        # The frozen stem/layers 1-3 execute once per training view, not every epoch.
        for view in ("original","augmented","contact"):
            indices = np.array([i for i,p in enumerate(items) if view!="contact" or p.contact_patch is not None])
            for start in range(0,len(indices),self.cnn_batch_size):
                selected = indices[start:start+self.cnn_batch_size]
                batch = (torch.from_numpy(np.stack([items[i].contact_patch for i in selected]))
                         if view=="contact" else source[selected])
                pixels = _pixels(batch,self.device)
                factors = torch.ones(len(selected),device=self.device)
                if view=="augmented":
                    pixels = _augment(pixels,generator,erase=False)
                    pixels,isolated = isolate_objects(pixels,generator)
                    donor_indices=[]
                    for i in selected:
                        pool = by_color[color[i]] if rng.random()<.5 else np.flatnonzero(color!=color[i])
                        donor_indices.append(int(rng.choice(pool if len(pool) else np.arange(len(items)))))
                    donors = _pixels(source[donor_indices],self.device)
                    pixels,retained,occluded = occlude_objects(pixels,donors,generator,
                                                              probability=.65,eligible_mask=~isolated)
                    factors *= torch.where(occluded,.5+.5*retained,1.)
                    counts['isolated']+=int(isolated.sum());counts['occluded']+=int(occluded.sum())
                    counts['same_color_occluders']+=int((occluded.cpu().numpy() & (color[donor_indices]==color[selected])).sum())
                if view=="contact":factors*=.5
                with torch.inference_mode(),torch.amp.autocast(self.device.type,enabled=amp):
                    features = front(pixels)
                feature_bank.append(features.cpu().to(torch.float16).clone())
                pixel_bank.append(pixels.cpu().to(torch.float16).clone())
                index_bank.append(torch.from_numpy(selected))
                weight_bank.append(factors.cpu())
                if view!="original":counts[view]+=len(selected)
        cached,pixels = torch.cat(feature_bank),torch.cat(pixel_bank)
        indices,factors = torch.cat(index_bank),torch.cat(weight_bank)
        del feature_bank,pixel_bank,front
        targets = torch.from_numpy(labels)[indices]
        training_weights = torch.from_numpy(weights)[indices]*factors[:,None]
        spatial = torch.from_numpy(geometry)[indices]
        tail = nn.DataParallel(model.tail,device_ids=devices[:2]) if multi else model.tail
        trainable=[p for p in tail.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(trainable,lr=self.lora_lr,weight_decay=.003)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=self.lora_epochs,eta_min=self.lora_lr*.08)
        scaler=torch.amp.GradScaler(self.device.type,enabled=amp)
        self.lora_report=dict(backbone="resnet50",pretrained=model.provenance["weights"],
                              storage_bits=model.provenance["storage_bits"],lora_modules=model.adapters,
                              trainable_parameters=sum(p.numel() for p in trainable),
                              total_parameters=sum(p.numel() for p in model.parameters()),
                              cached_views=len(cached),training_views=counts,epochs=[])
        print(f"ResNet50 LoRA: {self.lora_report}",flush=True)
        for epoch in range(self.lora_epochs):
            tail.train()
            order=rng.permutation(len(cached));losses=[]
            for start in range(0,len(order),self.cnn_batch_size):
                take=torch.from_numpy(order[start:start+self.cnn_batch_size])
                f=cached[take].to(self.device,dtype=torch.float32)
                x=pixels[take].to(self.device,dtype=torch.float32)
                g=spatial[take].to(self.device)
                target=targets[take].to(self.device);weight=training_weights[take].to(self.device)
                with torch.amp.autocast(self.device.type,enabled=amp):
                    output=tail(f,x,g);loss=output.sum()*0;offset=0
                    for j,(field,values) in enumerate(CLASSES.items()):
                        error=F.cross_entropy(output[:,offset:offset+len(values)],target[:,j],
                                              reduction="none",ignore_index=-1,label_smoothing=.02)
                        loss=loss+(error*weight[:,j]).sum()/weight[:,j].sum().clamp_min(1)
                        offset+=len(values)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable,5)
                scaler.step(optimizer);scaler.update();losses.append(float(loss.detach()))
            scheduler.step()
            record=dict(epoch=epoch+1,loss=float(np.mean(losses)),elapsed_seconds=round(perf_counter()-started,2))
            self.lora_report['epochs'].append(record)
            print(f"LoRA epoch {epoch+1}/{self.lora_epochs}: {record}",flush=True)
        model.eval()
        self.cnn=nn.DataParallel(model,device_ids=devices[:2]) if multi else model
        self.lora_report['seconds']=round(perf_counter()-started,2)
