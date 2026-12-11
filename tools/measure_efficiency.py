"""
Efficiency Measurement Tool
============================
Measures params, FLOPs, inference speed, and memory for FIANet variants.

Usage:
  python tools/measure_efficiency.py --model lite_full
  python tools/measure_efficiency.py --model lavt_one  # original FIANet
  python tools/measure_efficiency.py --compare          # compare all variants

Supports:
  - lite_base, lite_etf, lite_full (MobileNet-based)
  - lavt_one (original Swin-based FIANet)
"""

import torch, time, argparse, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def count_params(model):
    """Count total, trainable, and frozen parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return total, trainable, frozen


def count_flops(model, input_size=480):
    """Estimate FLOPs using fvcore if available."""
    try:
        from fvcore.nn import FlopCountAnalysis
        img = torch.randn(1, 3, input_size, input_size).cuda()
        text = torch.randint(0, 30522, (1, 20)).cuda()
        attn = torch.ones(1, 20).cuda()
        tgt = torch.ones(1, 20).cuda()
        pos = torch.ones(1, 20).cuda()
        flops = FlopCountAnalysis(model, (img, text, attn, tgt, pos))
        return flops.total()
    except ImportError:
        return -1


def measure_speed(model, input_size=480, batch_size=1, warmup=10, repeats=50):
    """Measure inference latency (ms)."""
    device = next(model.parameters()).device
    model.eval()

    img = torch.randn(batch_size, 3, input_size, input_size).to(device)
    text = torch.randint(0, 30522, (batch_size, 20)).to(device)
    attn = torch.ones(batch_size, 20).to(device)
    tgt = torch.ones(batch_size, 20).to(device)
    pos = torch.ones(batch_size, 20).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(img, text, attn, tgt, pos)
    torch.cuda.synchronize()

    # Timed runs
    times = []
    with torch.no_grad():
        for _ in range(repeats):
            start = time.perf_counter()
            _ = model(img, text, attn, tgt, pos)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

    return np.mean(times), np.std(times)


def measure_memory(model, input_size=480, batch_size=1):
    """Measure peak GPU memory during inference (MB)."""
    device = next(model.parameters()).device
    model.eval()

    img = torch.randn(batch_size, 3, input_size, input_size).to(device)
    text = torch.randint(0, 30522, (batch_size, 20)).to(device)
    attn = torch.ones(batch_size, 20).to(device)
    tgt = torch.ones(batch_size, 20).to(device)
    pos = torch.ones(batch_size, 20).to(device)

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(img, text, attn, tgt, pos)
    return torch.cuda.max_memory_allocated() / 1024**2


def build_model(model_name):
    """Build a model variant."""
    from args import get_parser
    parser = get_parser()
    args = parser.parse_args([])

    if model_name == 'lavt_one':
        from lib import segmentation as seg
        model = seg.lavt_one(pretrained='', args=args)
    elif model_name in ('lite_base', 'lite_etf', 'lite_full'):
        from lib import segmentation_lite as seg
        model = seg.__dict__[model_name](args=args)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model.cuda()


def print_model_breakdown(model, name):
    """Print parameter breakdown by module."""
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"{'Module':<40} {'Params':>10} {'Trainable':>10}")
    print(f"{'-'*40} {'-'*10} {'-'*10}")

    total_p, total_t = 0, 0
    for mod_name, mod in model.named_children():
        mp = sum(p.numel() for p in mod.parameters())
        mt = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        if mp > 0:
            print(f"{mod_name:<40} {mp:>10,} {mt:>10,}")
            total_p += mp; total_t += mt

    # Recursively check for important sub-modules
    for full_name, mod in model.named_modules():
        if full_name.count('.') == 1:  # one level deep
            mp = sum(p.numel() for p in mod.parameters())
            if mp > 10000 and mp < total_p * 0.8:  # significant but not parent
                mt = sum(p.numel() for p in mod.parameters() if p.requires_grad)
                print(f"  └ {full_name:<36} {mp:>10,} {mt:>10,}")

    print(f"{'-'*40} {'-'*10} {'-'*10}")
    print(f"{'TOTAL':<40} {total_p:>10,} {total_t:>10,}")
    print(f"\n  Trainable: {total_t/1e6:.2f}M / {total_p/1e6:.1f}M ({100*total_t/total_p:.1f}%)")


def compare_all():
    """Compare all variants side by side."""
    models = ['lavt_one', 'lite_base', 'lite_etf', 'lite_full']
    results = []

    for name in models:
        try:
            print(f"\nBuilding {name}...")
            model = build_model(name)

            total, trainable, frozen = count_params(model)
            speed_mean, speed_std = measure_speed(model)
            memory = measure_memory(model)
            flops = count_flops(model)

            results.append({
                'name': name,
                'total_M': total / 1e6,
                'trainable_M': trainable / 1e6,
                'trainable_pct': 100 * trainable / total,
                'speed_ms': speed_mean,
                'speed_std': speed_std,
                'memory_MB': memory,
                'gflops': flops / 1e9 if flops > 0 else -1
            })
            del model; torch.cuda.empty_cache()
        except Exception as e:
            print(f"  Failed: {e}")

    # Summary table
    print(f"\n{'='*90}")
    print(f"  EFFICIENCY COMPARISON")
    print(f"{'='*90}")
    print(f"{'Model':<15} {'Total(M)':>9} {'Train(M)':>9} {'Train%':>7} "
          f"{'Speed(ms)':>10} {'Memory(MB)':>11} {'GFLOPs':>8}")
    print(f"{'-'*15} {'-'*9} {'-'*9} {'-'*7} {'-'*10} {'-'*11} {'-'*8}")

    baseline = results[0] if results else None
    for r in results:
        speedup = f"{baseline['speed_ms']/r['speed_ms']:.1f}x" if baseline else "-"
        mem_save = f"{100*(1-r['memory_MB']/baseline['memory_MB']):.0f}%" if baseline else "-"
        print(f"{r['name']:<15} {r['total_M']:>9.1f} {r['trainable_M']:>9.2f} "
              f"{r['trainable_pct']:>6.1f}% {r['speed_ms']:>9.1f}ms "
              f"{r['memory_MB']:>8.0f}MB {r['gflops']:>8.1f}")
        if baseline and r != baseline:
            print(f"  {'':12} vs baseline: {speedup} speed, {mem_save} memory")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='lite_full',
                       choices=['lavt_one', 'lite_base', 'lite_etf', 'lite_full'])
    parser.add_argument('--compare', action='store_true',
                       help='Compare all variants')
    parser.add_argument('--input_size', type=int, default=480)
    args = parser.parse_args()

    if args.compare:
        compare_all()
    else:
        print(f"Building {args.model}...")
        model = build_model(args.model)
        print_model_breakdown(model, args.model)

        total, trainable, frozen = count_params(model)
        print(f"\n  Total params:    {total/1e6:.1f}M")
        print(f"  Trainable:       {trainable/1e6:.2f}M ({100*trainable/total:.1f}%)")
        print(f"  Frozen:          {frozen/1e6:.1f}M")

        print(f"\n  Measuring speed ({args.input_size}x{args.input_size})...")
        speed_mean, speed_std = measure_speed(model, input_size=args.input_size)
        print(f"  Inference:       {speed_mean:.1f} ± {speed_std:.1f} ms")

        memory = measure_memory(model, input_size=args.input_size)
        print(f"  GPU memory:      {memory:.0f} MB")

        flops = count_flops(model, input_size=args.input_size)
        if flops > 0:
            print(f"  FLOPs:           {flops/1e9:.2f} G")
