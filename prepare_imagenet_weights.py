"""Prepare permitted ImageNet classifier weights before an offline notebook run."""

from pathlib import Path
import json
import urllib.request

from packed_resnet import URL,build_archive


def main():
    folder=Path(__file__).resolve().parent/'pretrained'
    folder.mkdir(exist_ok=True)
    original=folder/'resnet50-11ad3fa6.pth'
    if not original.is_file():
        print('Downloading official torchvision ImageNet classifier weights',flush=True)
        urllib.request.urlretrieve(URL,original)
    report=build_archive(original,folder/'resnet50_imagenet5b.npz',bits=5)
    (folder/'weights_provenance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
