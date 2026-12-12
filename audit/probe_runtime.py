"""Read-only method-2 source/interface audit; run with the training Python and -B.

This imports the existing project. It never loads weights, datasets or trains.
The archive is a source reference, not a replacement ultralytics installation.
"""

import ast
import hashlib
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import subprocess
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="Can't initialize NVML")
warnings.filterwarnings("ignore", message="torch.meshgrid:.*")


def location(path):
    path = Path(path).resolve()
    if path.is_relative_to(ROOT):
        return "<repo>/" + path.relative_to(ROOT).as_posix()
    if path.is_relative_to(Path(sys.prefix)):
        return "<python-env>/" + path.relative_to(sys.prefix).as_posix()
    return "<external>/" + path.name


def symbol(obj):
    raw = getattr(obj, "fn", obj)  # Triton JITFunction wraps a Python function.
    path = inspect.getsourcefile(raw)
    tree = ast.parse(Path(path).read_bytes())
    definitions = [n.lineno for n in ast.walk(tree)
                   if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == raw.__name__]
    return {"module": raw.__module__, "name": raw.__name__,
            "source": location(path), "definition_lines": definitions,
            "signature": str(inspect.signature(raw))}


def main():
    import torch
    import torch.nn.functional as F
    import ultralytics
    from ultralytics.nn import tasks

    torch.set_num_threads(2)
    torch.manual_seed(0)
    blocks = importlib.import_module("ultralytics.nn.extra_modules.block")
    enc = importlib.import_module("ultralytics.nn.extra_modules.transformer")
    mobile = importlib.import_module("ultralytics.nn.extra_modules.MobileUViT")
    ls = importlib.import_module("ultralytics.nn.backbone.lsnet")
    groups = {
        blocks: ["C2f_LGLB", "C2f_LSBlock", "LSBlock", "SNI", "GSConvE", "C2f"],
        mobile: ["LGLBlock", "LocalAgg", "CMlp", "SelfAttn", "GlobalSparseAttn", "Mlp"],
        ls: ["Block", "LSConv", "LKP", "SKA", "SkaFn", "_grid", "_idx",
             "ska_fwd", "ska_bwd_x", "ska_bwd_w", "Conv2d_BN", "FFN", "Residual"],
        enc: ["LRSA", "TransformerEncoderLayer_LRSA", "DynamicPosBias", "DPB_Attention",
              "TransformerEncoderLayer_DPB", "LayerNorm"],
        tasks: ["Concat", "RepC3", "AIFI", "parse_model", "yaml_model_load"],
    }
    result = {"python": sys.version.split()[0], "python_executable": "<python-env>/bin/python",
              "ultralytics_file": location(ultralytics.__file__),
              "ultralytics_version": ultralytics.__version__,
              "tasks_file": location(tasks.__file__), "packages": {}, "symbols": {}}
    for name in ["torch", "torchvision", "timm", "triton", "numpy", "einops", "PyYAML",
                 "pytorch-wavelets", "scipy", "thop", "mmcv", "mmengine", "ultralytics"]:
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = "not installed as a distribution"
    result["cuda"] = {"torch_build": torch.version.cuda, "available": torch.cuda.is_available(),
                      "device_count": torch.cuda.device_count()}
    if torch.cuda.is_available():
        result["cuda"]["gpu"] = torch.cuda.get_device_name(0)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True)
    result["cuda"]["nvidia_smi_returncode"] = smi.returncode
    result["cuda"]["nvidia_smi"] = (smi.stdout + smi.stderr).strip()
    for module, names in groups.items():
        for name in names:
            result["symbols"][module.__name__ + "." + name] = symbol(getattr(module, name))
    result["registry"] = {name: symbol(getattr(tasks, name)) for name in
                          ["C2f_LGLB", "C2f_LSBlock", "TransformerEncoderLayer_LRSA",
                           "TransformerEncoderLayer_DPB", "SNI", "GSConvE", "Concat", "RepC3", "AIFI"]}
    result["lsblock_alias_is_lsnet_Block"] = blocks.LSBlock is ls.Block
    result["internal_symbols_exported_by_tasks"] = {
        name: hasattr(tasks, name) for name in ["LRSA", "DynamicPosBias", "DPB_Attention", "LSBlock"]}
    result["checks"] = {}
    checks = result["checks"]
    with torch.no_grad():
        # Observe the original projections without replacing attention implementations.
        lrsa = enc.TransformerEncoderLayer_LRSA(256, 1024).eval()
        for h, w in [(20, 20), (20, 30)]:
            shapes = {}
            handles = []
            for name in ["q", "kv"]:
                def hook(module, args, out, key=name):
                    shapes[key] = {"input": list(args[0].shape), "output": list(out.shape)}
                handles.append(getattr(lrsa.attn, name).register_forward_hook(hook))
            out = lrsa(torch.randn(1, 256, h, w))
            for handle in handles:
                handle.remove()
            checks[f"lrsa_{h}x{w}"] = {"projections": shapes, "output": list(out.shape),
                                      "heads": lrsa.attn.num_heads}
        dpb = enc.TransformerEncoderLayer_DPB(256, 1024, num_heads=4).eval()
        out = dpb(torch.randn(1, 256, 20, 20))
        attn = dpb.dpb_attention
        checks["dpb_20x20"] = {"output": list(out.shape), "requested_heads": 4,
                               "actual_heads": attn.num_heads, "group_size": list(attn.group_size),
                               "bias_input": list(attn.biases.shape),
                               "bias_output": list(attn.pos(attn.biases).shape),
                               "pos_hidden_dim": attn.pos.pos_dim,
                               "relative_position_index": list(attn.relative_position_index.shape)}
        try:
            dpb(torch.randn(1, 256, 16, 16))
            checks["dpb_16x16"] = {"unexpected_success": True}
        except RuntimeError as exc:
            checks["dpb_16x16"] = {"expected_error": str(exc)}
        for name, module in [("C2f_LGLB", blocks.C2f_LGLB(32, 32)),
                             ("SNI", blocks.SNI(2)), ("GSConvE", blocks.GSConvE(32, 32)),
                             ("RepC3", tasks.RepC3(32, 32))]:
            out = module.eval()(torch.randn(1, 32, 8, 8))
            checks[name] = {"output": list(out.shape)}
        checks["Concat"] = {"output": list(tasks.Concat(1)([torch.zeros(1, 16, 4, 4)] * 2).shape)}
        # Exercise existing parser branches using in-memory model dictionaries only.
        for name, args in [("C2f_LGLB", [32]), ("C2f_LSBlock", [32]), ("RepC3", [32, 0.5]),
                           ("GSConvE", [32]), ("SNI", [2]),
                           ("TransformerEncoderLayer_LRSA", [64, 4]),
                           ("TransformerEncoderLayer_DPB", [64, 4])]:
            model, save = tasks.parse_model({"nc": 3, "backbone": [[-1, 2 if name in
                ("C2f_LGLB", "C2f_LSBlock", "RepC3") else 1, name, args]], "head": []}, 32, verbose=False)
            checks["parse_" + name] = {"type": type(model[0]).__name__, "parameters": model[0].np,
                                       "internal_repeats": len(model[0].m) if hasattr(model[0], "m") else None}
    # One tiny native-operator numerical/gradient check; no optimizer or training loop.
    try:
        x = torch.randn(1, 16, 4, 4, device="cuda", requires_grad=True)
        w = torch.randn(1, 2, 9, 4, 4, device="cuda", requires_grad=True)
        actual = ls.SKA()(x, w)
        patches = F.unfold(x, 3, padding=1).reshape(1, 16, 9, 4, 4)
        reference = (patches * w[:, torch.arange(16, device=x.device) % 2]).sum(2)
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
        grad = torch.randn_like(actual)
        ga = torch.autograd.grad(actual, (x, w), grad, retain_graph=True)
        gr = torch.autograd.grad(reference, (x, w), grad)
        for a, b in zip(ga, gr):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        checks["SKA_cuda"] = {"forward_and_gradients_match_unfold": True}
        with torch.no_grad():
            checks["C2f_LSBlock_cuda"] = {"output": list(
                blocks.C2f_LSBlock(32, 32).eval().cuda()(torch.randn(1, 32, 8, 8, device="cuda")).shape)}
    except Exception as exc:
        # Remove host-specific paths from compiler diagnostics before publishing.
        message = str(exc).replace(str(ROOT), "<repo>").replace(sys.prefix, "<python-env>")
        checks["SKA_cuda"] = {"error_type": type(exc).__name__, "error": message}
    imports = []
    for name, module in sorted(sys.modules.copy().items()):
        path = getattr(module, "__file__", None)
        if name.startswith("ultralytics.nn") and path and Path(path).suffix == ".py":
            imports.append({"module": name, "source": location(path),
                            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()})
    result["loaded_nn_modules"] = imports
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
