import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_rank, ts_decay_linear, ts_corr, ts_delta, multiply

def factor_0296(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_decay_linear(ts_corr(vwap, ts_delta(close, 7), 5.5), 10.0), 7.0))
    中文描述: 该创新因子结合了价格、成交量权重价格（VWAP）和动量的概念。它首先计算成交量加权平均价（VWAP）与7天前收盘价变化的瞬时动量在过去5.5天的相关性（ts_corr(vwap, ts_delta(close, 7), 5.5)），这旨在捕捉价格变动与交易强度之间的同步性。接着，对这个相关性进行10天的线性衰减处理（ts_decay_linear(..., 10.0)），以赋予近期数据更大的权重，同时考虑时间序列的平滑性。最后，对衰减后的相关性值计算其在过去7天内的排名（ts_rank(..., 7.0)），并取负值。负号是为了将较高的负相关性或持续性差的股票排在前面，这可能预示着价值回归或潜在的反转机会。该因子旨在识别那些量价关系不稳定，或者短期价格动量与成交量趋势之间存在背离的股票，可能反映了市场情绪的变化或非理性行为。
    应用场景：
    1. 反转策略：因子值越低（负值越大），可能表明近期价格动量与VWAP的相关性越差或越不稳定，预示着该股票可能存在反转机会，适合构建多头或空头组合。
    2. 风险管理：识别那些量价背离或缺乏持续性的股票，帮助投资者规避潜在的价格波动风险。
    3. 市场情绪分析：较低的因子值可能反映市场对该股票的关注度下降或交易意愿减弱，可作为辅助判断市场情绪的指标。
    """
    # 1. 计算 ts_delta(close, 7)
    close_delta_7 = ts_delta(data['close'], 7)
    
    # 2. 计算 ts_corr(vwap, ts_delta(close, 7), 5.5)
    vwap_momentum_corr = ts_corr(data['vwap'], close_delta_7, 5.5)
    
    # 3. 计算 ts_decay_linear(ts_corr(vwap, ts_delta(close, 7), 5.5), 10.0)
    decayed_corr = ts_decay_linear(vwap_momentum_corr, 10.0)
    
    # 4. 计算 ts_rank(ts_decay_linear(ts_corr(vwap, ts_delta(close, 7), 5.5), 10.0), 7.0)
    ranked_decayed_corr = ts_rank(decayed_corr, 7.0)
    
    # 5. 计算 -1 * ts_rank(...)
    factor = multiply(-1, ranked_decayed_corr)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()