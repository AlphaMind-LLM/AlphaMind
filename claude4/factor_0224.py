import inspect
import numpy as np
from operators import ts_corr, sign, subtract, log, add, ts_std_dev, multiply, ts_scale, ts_delta

def factor_0224(data, **kwargs):
    """
    数学表达式: ts_scale(multiply(sign(subtract(ts_corr(open, vol, 10), ts_corr(high, ts_delta(close, 1), 5))), log(add(1, ts_std_dev(returns, 20)))))
    中文描述: 本因子旨在捕捉市场情绪和潜在力量平衡的动态变化，通过结合量价相关性的方向性差异与收益率波动率强度。其核心思想是，开盘价与成交量的短期相关性（反映开盘情绪），与最高价和收盘价日变化的短期相关性（反映日内价格路径的协同性）之间的差异，如果这种差异发生在高收益率波动率的背景下，则可能预示着市场结构性变化。
    """

    # 1. 计算第一部分：情绪方向差异
    corr_open_vol = ts_corr(data['open'], data['vol'], 10)
    delta_close = ts_delta(data['close'], 1)
    corr_high_delta_close = ts_corr(data['high'], delta_close, 5)
    sentiment_diff_sign = sign(subtract(corr_open_vol, corr_high_delta_close))

    # 2. 计算第二部分：收益率波动率强度
    std_dev_returns = ts_std_dev(data['returns'], 20)
    volatility_intensity = log(add(1, std_dev_returns))
    
    # 3. 两部分相乘
    factor_raw = multiply(sentiment_diff_sign, volatility_intensity)

    # 4. 标准化
    factor = ts_scale(factor_raw)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
