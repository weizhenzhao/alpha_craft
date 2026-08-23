"""baostock stub: datas.py 在顶层 import baostock，但因子计算不用它。"""
class _Stub:
    def __getattr__(self, name):
        raise RuntimeError(f"baostock stub: {name} 未实现（因子计算不需要 baostock）")
