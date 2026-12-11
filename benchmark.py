import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import torch
from thop import profile
from lib import segmentation
from args import get_parser


def main():
    device = 'cuda:0'
    parser = get_parser()
    args = parser.parse_args([])
    args.ck_bert = './bert-base-uncased'
    args.pretrained_swin_weights = ''

    print('Building model (FDG-VLfuse, lavt_one)...')
    model = segmentation.__dict__['lavt_one'](pretrained='', args=args).to(device)
    model.eval()

    params = sum(p.numel() for p in model.parameters())
    print(f'Params: {params/1e6:.3f} M')

    img = torch.randn(1, 3, 480, 480).to(device)
    text = torch.randint(0, 30522, (1, 20)).to(device)
    att = (text != 0).long().to(device)

    flops, _ = profile(model, inputs=(img, text, att, att, att), verbose=False)
    print(f'FLOPs: {flops/1e9:.3f} G')

    with torch.no_grad():
        for _ in range(5):
            model(img, text, att, att, att)
        torch.cuda.synchronize()
        N = 30
        t0 = time.time()
        for _ in range(N):
            model(img, text, att, att, att)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / N
    print(f'FPS: {1.0/dt:.2f} (avg {dt*1000:.2f} ms)')


if __name__ == '__main__':
    main()
