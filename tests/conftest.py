from pathlib import Path

# 将测试临时数据库留在项目内，兼容受限 Windows 环境。
(Path(__file__).resolve().parents[1] / "artifacts").mkdir(exist_ok=True)
