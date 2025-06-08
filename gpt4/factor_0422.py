import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_rank, sign, ts_delta, ts_std_dev, multiply, divide, add

def factor_0422(data, **kwargs):
    """
    数学表达式: (ts_rank(volume, 32) * sign(ts_delta(close, 1))) / (ts_std_dev(close, 10) + 0.001)
    中文描述: 这个创新因子被称为“自适应量价动量震荡器”。它综合了成交量排名、收盘价方向变化以及价格波动水平。具体来说，因子首先计算过去32天成交量的排名百分比 (ts_rank(volume, 32))，以衡量当前成交量在历史成交量中的相对强度。然后，它根据收盘价的每日变化方向给予正负号 (sign(ts_delta(close, 1)))，捕捉价格的短期趋势。最后，它将这两部分相乘，并除以过去10天收盘价的标准差 (ts_std_dev(close, 10))，并通过一个极小的常数0.001避免除以零，从而对价格波动进行自适应调整。该因子的设计理念是：在成交量相对较高、价格趋势明确（无论是上涨或下跌）且波动性适中的情况下，产生更强的信号。高正值可能表明在相对高成交量下价格上涨，并且波动性适中；高负值则可能表明在相对高成交量下价格下跌，波动性适中。
    应用场景：
    1. **趋势识别与确认**：因子为正且持续上升可能预示着股票在放量上涨，趋势得到确认；同理，持续为负且下降可能预示放量下跌。
    2. **反转信号潜伏**：当因子值在显著趋势后出现背离（例如，价格仍在上涨但因子值开始下降），可能预示着动能衰竭和潜在反转。
    3. **交易策略过滤**：可作为现有趋势策略的辅助指标，例如，在买入趋势股票时，优先选择因子值为正且稳定的标的。
    4. **波动率自适应**：通过除以标准差，因子可以根据当前市场的波动性自动调整信号强度，避免在极端波动（高标准差）时产生过于激进的信号，或在低波动性时也能捕捉到有效信号。
    """
    # 1. 计算 ts_rank(volume, 32) 参考 factor_0034 进行修改
    volume_rank = ts_rank(data['vol'], 32)

    # 2. 计算 sign(ts_delta(close, 1)) 参考 factor_0011 进行修改
    close_delta = ts_delta(data['close'], 1)
    close_direction = sign(close_delta)

    # 3. 计算 ts_std_dev(close, 10)
    close_std = ts_std_dev(data['close'], 10)
    # 避免除以零
    close_std_plus_epsilon = add(close_std, 0.001)

    # 4. 组合计算: (volume_rank * close_direction) / close_std_plus_epsilon
    numerator = multiply(volume_rank, close_direction)
    factor = divide(numerator, close_std_plus_epsilon)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()