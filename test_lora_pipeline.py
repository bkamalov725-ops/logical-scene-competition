"""Checks that distinguish frozen pretrained weights from actual learned adapters."""

from pathlib import Path
from contextlib import chdir,redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import Mock,patch
from uuid import uuid4

import numpy as np
import torch
from torch import nn

from fast_instance_vision import FastInstanceVision, _RawVision
from lora_vision import LoRAConv1x1, ResNet50LoRA
from packed_resnet import pack_codes, unpack_codes, read_state
from run_lora import initialize_accelerator,memory_peaks
from solve import read_split


ROOT=Path(__file__).resolve().parent
WEIGHTS=ROOT/'pretrained/resnet50_imagenet5b.npz'
torch.set_num_threads(2)


class OneObjectSplitter:
    side=48
    batch_size=32
    threshold=.65

    def predict(self,images):
        count=len(images)
        return np.zeros((count,2,48,48),np.float32),np.tile([1.,0.,0.,0.],(count,1))


class LoraTests(unittest.TestCase):
    def test_packed_codes_roundtrip_non_aligned_size(self):
        for bits in (4,5,6):
            data=np.random.default_rng(8).integers(0,2**bits,size=111,dtype=np.uint8)
            np.testing.assert_array_equal(unpack_codes(pack_codes(data,bits),len(data),bits),data)

    @unittest.skipUnless(WEIGHTS.is_file(),"Prepare the optional ImageNet weights locally")
    def test_pretrained_archive_is_finite_and_complete(self):
        state,meta=read_state(WEIGHTS)
        self.assertEqual(meta['weights'],'IMAGENET1K_V2')
        self.assertEqual(meta['storage_bits'],5)
        self.assertIn('layer4.2.conv3.weight',state)
        self.assertTrue(all(torch.isfinite(t).all() for t in state.values()))
        self.assertNotIn('fc.weight',state)

    def test_lora_starts_as_original_and_updates_only_adapters(self):
        torch.manual_seed(4)
        conv=nn.Conv2d(8,12,1,stride=2,bias=False)
        before=conv.weight.detach().clone()
        layer=LoRAConv1x1(conv,rank=3,alpha=6)
        x=torch.randn(4,8,10,10)
        torch.testing.assert_close(layer(x),conv(x))
        optimizer=torch.optim.Adam([p for p in layer.parameters() if p.requires_grad],lr=.01)
        loss=layer(x).square().mean();loss.backward();optimizer.step()
        torch.testing.assert_close(conv.weight,before)
        self.assertIsNone(conv.weight.grad)
        self.assertGreater(float(layer.up.weight.detach().abs().sum()),0)

    @unittest.skipUnless(WEIGHTS.is_file(),"Prepare the optional ImageNet weights locally")
    def test_resnet_front_and_batchnorm_frozen_tail_and_contours_train(self):
        model=ResNet50LoRA(WEIGHTS,np.zeros(8),np.ones(8),side=48)
        model.train()
        self.assertEqual(model.adapters,7)
        self.assertFalse(model.front.training)
        self.assertTrue(all(not p.requires_grad for p in model.front.parameters()))
        for m in model.tail.backbone.modules():
            if isinstance(m,nn.BatchNorm2d):self.assertFalse(m.training)
        for name,p in model.tail.backbone.named_parameters():
            self.assertEqual(p.requires_grad,('.down.weight' in name or '.up.weight' in name))
        pixels=torch.randn(2,4,48,48);pixels[:,3]=(pixels[:,3]>0).float()
        result=model(pixels,torch.zeros(2,8))
        self.assertEqual(tuple(result.shape),(2,7))
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(result).all())
        self.assertIsNotNone(model.tail.contours[0].weight.grad)
        self.assertIsNotNone(model.tail.backbone[0].conv1.up.weight.grad)
        self.assertIsNone(model.front.layers[0].weight.grad)

    @unittest.skipUnless((ROOT/'data/train.csv').is_file(),"Supply competition data locally")
    def test_raw_process_extraction_matches_serial_and_no_context_duplication(self):
        _,paths=read_split(ROOT/'data','train')
        paths=dict(list(paths.items())[:24])
        vision=FastInstanceVision(process_workers=2,workers=2,cnn_device='cpu',variant='recall',
                                  max_regions=24,instance_batch_size=32)
        vision._fit_background(paths)
        parallel=vision._raw_all(paths,whole=True)
        vision.process_workers=1
        serial=vision._raw_all(paths,whole=True)
        for key in paths:
            self.assertEqual(len(serial[key]),len(parallel[key]))
            for a,b in zip(serial[key],parallel[key]):np.testing.assert_allclose(a.features,b.features)
        vision.splitter=OneObjectSplitter()
        vision.instance_report={'extractions':[]}
        completed=vision._extract_all(paths,training=False)
        for key in paths:
            self.assertEqual(len(serial[key]),len(completed[key]))
            for before,after in zip(serial[key],completed[key]):
                np.testing.assert_allclose(before.features,after.features,rtol=1e-5,atol=1e-5)
                self.assertAlmostEqual(before.detection.confidence,after.detection.confidence,places=6)
                self.assertEqual(tuple(after.patch.shape),(4,48,48))


class PackagingTests(unittest.TestCase):
    @staticmethod
    def weight_source():
        document=json.loads((ROOT/'logical_scene_ResNet50_LoRA_50min_T4x2_fixed.ipynb').read_text(encoding='utf-8'))
        return ''.join(next(c for c in document['cells'] if c['id']=='offline_weights')['source'])

    def test_source_below_kaggle_limit_and_complete_package_below_contest_limit(self):
        path=ROOT/'logical_scene_ResNet50_LoRA_50min_T4x2_fixed.ipynb'
        self.assertLess(path.stat().st_size,1_000_000)
        if WEIGHTS.is_file():
            self.assertLess(path.stat().st_size+WEIGHTS.stat().st_size,20_000_000)
        document=json.loads(path.read_text(encoding='utf-8'))
        source_bytes=sum(len(''.join(c['source']).encode('utf-8')) for c in document['cells'])
        self.assertLess(source_bytes,1_000_000)
        self.assertNotIn('PACKED_IMAGENET',self.weight_source())

    @unittest.skipUnless(WEIGHTS.is_file(),"Prepare the optional ImageNet weights locally")
    def test_offline_loader_verifies_explicit_supplied_file(self):
        namespace={'Path':Path}
        with chdir(ROOT),redirect_stdout(StringIO()):
            exec(compile(self.weight_source(),'offline_weights','exec'),namespace)
        self.assertEqual(namespace['WEIGHT_PATH'],WEIGHTS.resolve())

    def test_missing_and_corrupt_inputs_fail_before_training(self):
        work=ROOT.parent/'tmp'/('lora_weight_input_test_'+uuid4().hex)
        work.mkdir(parents=True)
        # Keep this isolated workspace for diagnosis; no recursive cleanup.
        def isolated_path(value):
            return work/'kaggle_input' if str(value)=='/kaggle/input' else Path(value)
        with chdir(work),redirect_stdout(StringIO()):
            with self.assertRaisesRegex(FileNotFoundError,'Add Input'):
                exec(compile(self.weight_source(),'offline_weights','exec'),{'Path':isolated_path})
            (work/'resnet50_imagenet5b.npz').write_bytes(b'corrupted input')
            with self.assertRaisesRegex(RuntimeError,'Wrong or damaged'):
                exec(compile(self.weight_source(),'offline_weights','exec'),{'Path':isolated_path})


class CudaStartupTests(unittest.TestCase):
    def test_fresh_cuda_is_initialized_before_allocating_without_resetting_stats(self):
        events=[]
        cuda=Mock()
        cuda.is_available.return_value=True
        cuda.device_count.return_value=2
        cuda.init.side_effect=lambda:events.append('init')
        cuda.set_device.side_effect=lambda i:events.append(('primary',i))
        cuda.get_device_name.side_effect=lambda i:f'T4 {i}'
        cuda.reset_peak_memory_stats.side_effect=RuntimeError('Invalid device argument')
        def allocate(size,device):
            self.assertIn('init',events)
            events.append(('probe',device))
            return object()
        with patch('run_lora.torch.cuda',cuda),patch('run_lora.torch.empty',side_effect=allocate):
            hardware,device=initialize_accelerator()
        self.assertEqual(hardware,['T4 0','T4 1'])
        self.assertEqual(device,'cuda:0')
        self.assertEqual(events,['init',('primary',0),('probe','cuda:0'),('probe','cuda:1')])
        cuda.manual_seed_all.assert_called_once_with(42)
        cuda.reset_peak_memory_stats.assert_not_called()

    def test_cpu_smoke_does_not_touch_cuda(self):
        with patch('run_lora.torch.cuda') as cuda:
            self.assertEqual(initialize_accelerator(cpu_smoke=True),([],"cpu"))
            self.assertFalse(cuda.mock_calls)

    def test_missing_gpu_still_fails_in_production(self):
        with patch('run_lora.torch.cuda.is_available',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'Select GPU'):
                initialize_accelerator()

    def test_optional_memory_statistics_failure_does_not_abort(self):
        with patch('run_lora.torch.cuda.max_memory_allocated',side_effect=[1024**2,RuntimeError('Invalid device argument')]):
            peaks,warnings=memory_peaks(2)
        self.assertEqual(peaks,[1.,None])
        self.assertEqual(len(warnings),1)
        self.assertIn('GPU 1',warnings[0])


if __name__=='__main__':unittest.main(verbosity=2)
