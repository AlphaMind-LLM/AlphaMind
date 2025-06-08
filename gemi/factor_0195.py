import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import subtract, multiply, divide, add, rank, ts_delta, ts_std_dev, ts_decay_linear

def factor_0195(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_delta(add(close, open), 1)) * rank(rank(ts_std_dev(close, 20)) / ts_decay_linear(rank(close/vwap), 10)))
    中文描述: 该因子结合了价格波动、价格偏离以及成交量加权平均价的元素，旨在捕捉市场中由于快速价格变化和成交量异常活跃导致的潜在反转机会。具体来说，因子计算的是负的（收盘价与开盘价之和的一阶差分）的排名，乘以（收盘价20日标准差的排名）除以（收盘价相对于VWAP比率的线性衰减排名）的排名。较高的因子值可能预示着短期内价格的剧烈波动或偏离，随后可能出现均值回归或反转。应用场景包括：1. 短期反转策略：寻找因子值较高或较低的股票，预期将出现价格反转；2. 风险管理：识别价格剧烈波动或存在显著偏离的股票，作为风险预警指标；3. 市场情绪捕捉：结合价格和成交量信息，辅助判断市场情绪的极端情况。
    """
    # 1. 计算 (close + open)
    close_plus_open = add(data['close'], data['open'])
    
    # 2. 计算 ts_delta(close + open, 1)
    delta_close_open = ts_delta(close_plus_open, 1)
    
    # 3. 计算 rank(ts_delta(close + open, 1))
    rank_delta_close_open = rank(delta_close_open)
    
    # 4. 计算 -1 * rank(ts_delta(close + open, 1))
    negative_rank_delta = multiply(-1, rank_delta_close_open)
    
    # 5. 计算 ts_std_dev(close, 20)
    std_dev_close = ts_std_dev(data['close'], 20)
    
    # 6. 计算 rank(ts_std_dev(close, 20))
    rank_std_dev_close = rank(std_dev_close)
    
    # 7. 计算 close / vwap
    close_div_vwap = divide(data['close'], data['vwap'])
    
    # 8. 计算 rank(close / vwap)
    rank_close_div_vwap = rank(close_div_vwap)
    
    # 9. 计算 ts_decay_linear(rank(close / vwap), 10)
    decay_linear_rank_close_div_vwap = ts_decay_linear(rank_close_div_vwap, 10)
    
    # 10. 计算 rank(ts_std_dev(close, 20)) / ts_decay_linear(rank(close / vwap), 10)
    ratio_part = divide(rank_std_dev_close, decay_linear_rank_close_div_vwap)
    
    # 11. 计算 rank(rank(ts_std_dev(close, 20)) / ts_decay_linear(rank(close/vwap), 10))
    rank_ratio_part = rank(ratio_part)
    
    # 12. 最终因子计算
    factor = multiply(negative_rank_delta, rank_ratio_part)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()