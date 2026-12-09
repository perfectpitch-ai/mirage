import ast
p = "/opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang/e2e_decode.py"
src = open(p).read()
old = """        _HP_TAB_PIN = torch.tensor(_loc + _rows, dtype=torch.int32).pin_memory()
        _HP_TAB_BUF = _tb
t0 = time.perf_counter()"""
new = """        _HP_TAB_PIN = torch.tensor(_loc + _rows, dtype=torch.int32).pin_memory()
        _HP_TAB_BUF = _tb
        print(f"  hptables: host fill armed ({T + T * _W} int32 pinned)", flush=True)
t0 = time.perf_counter()"""
assert src.count(old) == 1, "anchor=%d" % src.count(old)
src = src.replace(old, new)
ast.parse(src)
open(p, "w").write(src)
print("ok")
