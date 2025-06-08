import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_corr, ts_delta, ts_std_dev, rank, adv, multiply, add, divide
import numpy as np

def factor_0117(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_corr(returns, ts_delta(vwap, 1), 5))) + (rank(ts_std_dev(close, 10)) / rank(adv20))
    中文描述: 本因子旨在捕捉短期动量反转与市场波动率及流动性之间的复杂关系。因子核心逻辑是将近期收益率与成交量加权平均价变化的相关性排名取负，作为动量反转的信号，同时结合收盘价标准差的排名与20日平均成交额排名之比，作为波动率与流动性调整项。具体而言，负值化的收益率与VWAP短期变化的相关性反映了价格上涨是否伴随VWAP同步上升，从而判断动量强度；标准差反映价格波动程度，与平均成交额排名之比则在一定程度上衡量了价格波动效率。该因子数值越大，可能预示着股票具有较强的动量反转潜力（价格与VWAP短期相关性弱或负相关），且波动性相对较高而流动性效率较低，这可能预示着短期内超买或超卖，存在反转机会。反之，因子数值越小，可能表明股票动量持续性较好，波动性适中且流动性效率较高。
    
    应用场景：
    1. 动量反转策略：因子值较高的股票可能预示着短期内超买，存在下跌风险，或超卖，存在上涨机会。结合因子正负方向，用于构建反转策略。
    2. 风险管理：因子结合了波动率和流动性，可以用于识别高风险或低流动性的股票，辅助风险控制。
    3. 多因子模型：作为多因子模型中的一个组成部分，与其他基本面、技术面因子结合，提升选股或择时效果。
    """
    # Part 1: Momentum Reversal Component
    # 1.1 Calculate ts_delta(vwap, 1)
    vwap_delta_1 = ts_delta(data['vwap'], 1)
    
    # 1.2 Calculate ts_corr(returns, vwap_delta_1, 5)
    corr_returns_vwap_delta = ts_corr(data['returns'], vwap_delta_1, 5)
    
    # 1.3 Calculate rank(corr_returns_vwap_delta)
    rank_corr = rank(corr_returns_vwap_delta)
    
    # 1.4 Calculate -1 * rank(corr_returns_vwap_delta)
    momentum_reversal_component = multiply(-1, rank_corr)

    # Part 2: Volatility and Liquidity Adjustment Component
    # 2.1 Calculate ts_std_dev(close, 10)
    std_dev_close_10 = ts_std_dev(data['close'], 10)
    
    # 2.2 Calculate rank(std_dev_close_10)
    rank_std_dev = rank(std_dev_close_10)
    
    # 2.3 Calculate adv20
    data['adv20'] = adv(data['vol'], 20)
    
    # 2.4 Calculate rank(adv20)
    rank_adv20 = rank(data['adv20'])
    
    # Handle potential division by zero for rank_adv20 if all values are identical or NaN
    # Replace 0 or NaN with a small non-zero number to avoid errors, or handle as per policy.
    # For this example, let's replace 0 with NaN if it occurs in rank_adv20, and then fill NaN with 1 (neutral effect).
    rank_adv20 = rank_adv20.replace(0, np.nan).fillna(1)

    # 2.5 Calculate rank(ts_std_dev(close, 10)) / rank(adv20)
    vol_liquidity_component = divide(rank_std_dev, rank_adv20)
    
    # Combine the two components
    factor = add(momentum_reversal_component, vol_liquidity_component)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    del data['adv20'] # Clean up temporary column
    return data.sort_index()