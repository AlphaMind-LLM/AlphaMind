import inspect
import os
import sys
import numpy as np
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_delay, abs, subtract, multiply, divide, ts_sum, ts_std_dev, sign, ts_delta

def factor_0164(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_corr(returns, ts_delay(vol, 5), 10))) * rank(divide(subtract(close, open), ts_sum(abs(subtract(close, open)), 20))) - (0.5 * rank(divide(subtract(vwap, ts_delay(vwap, 10)), ts_std_dev(vwap, 10)) * sign(ts_delta(vwap, 1))))
    中文描述: 该创新性因子旨在捕捉在波动市场中的反转潜力、量价关系的异常以及动量趋势的变化。它综合了多个维度：
    1. 成交量滞后相关性：计算过去10日收益率与滞后5日成交量的负相关性，并进行排名。这部分承接了参考因子factor_0005.py中对开盘价与成交量相关性的关注，并结合了factor_0035.py中对收益率动量的处理，旨在捕捉价格变动与滞后成交量之间的反向关系，负相关越高可能意味着价格趋势即将面临反转。
    2. 日内波动强度与方向：计算当日开盘价与收盘价差值占过去20日绝对日内波动总和的比例，并进行排名。这部分扩展了factor_0035.py中对(close-open)的考量，将其标准化为日内波动强度，并借鉴factor_0046.py中对(high-close)的处理，旨在衡量当日价格波动的相对强度。
    3. VWAP趋势与波动率结合：计算成交量加权平均价与10日前VWAP差值的排序，并进一步通过VWAP自身的10日标准差进行标准化，并乘以VWAP一日差分的符号。这部分是创新的核心，它借鉴了factor_0046.py中对VWAP变化的关注，并结合factor_0016.py中对价格两次差分的处理，通过引入标准差对VWAP的变化进行风险调整，并利用sign函数捕捉其短期趋势方向，旨在更精细地识别VWAP趋势的“健康度”和潜在的反转点。

    应用场景：
    - 反转策略：因子值较低可能预示过度下跌或超买后回调，寻找潜在反弹机会。
    - 趋势跟踪辅助：因子值变化可能提示现有趋势的潜在疲软或加速。
    - 异动检测：识别量价关系或日内波动出现异常的股票，适用于短线交易捕捉情绪变化。
    - 风险管理：作为多因子模型中的风险因子之一，辅助判断市场情绪和波动程度。
    """

    # 1. 计算 (returns) 与 ts_delay(vol, 5) 在 10 日内的相关性，并取负排名
    corr_returns_vol_delayed = ts_corr(data['returns'], ts_delay(data['vol'], 5), 10)
    term1 = multiply(-1, rank(corr_returns_vol_delayed, 2))

    # 2. 计算日内波动强度并排名
    close_minus_open = subtract(data['close'], data['open'])
    abs_close_minus_open = abs(close_minus_open)
    ts_sum_abs_close_minus_open = ts_sum(abs_close_minus_open, 20)
    # 防止除数为零，对ts_sum_abs_close_minus_open进行处理
    ts_sum_abs_close_minus_open = ts_sum_abs_close_minus_open.replace(0, np.nan) # 或者替换为非常小的正数
    daily_volatility_strength = divide(close_minus_open, ts_sum_abs_close_minus_open)
    term2 = rank(daily_volatility_strength, 2)

    # 3. 计算 VWAP 趋势与波动率结合项，并排名
    vwap_minus_delay_vwap = subtract(data['vwap'], ts_delay(data['vwap'], 10))
    ts_std_dev_vwap = ts_std_dev(data['vwap'], 10)
    # 防止除数为零，对ts_std_dev_vwap进行处理
    ts_std_dev_vwap = ts_std_dev_vwap.replace(0, np.nan) # 或者替换为非常小的正数

    # 使用ts_delta(vwap, 1)来获取VWAP的一日变化方向
    vwap_delta_1 = ts_delta(data['vwap'], 1)
    vwap_trend_direction = sign(vwap_delta_1)
    
    # 组合趋势、波动率和方向
    # 当ts_std_dev_vwap为NaN时，divide操作结果为NaN，不会引起除零错误
    vwap_adjusted_trend = multiply(divide(vwap_minus_delay_vwap, ts_std_dev_vwap), vwap_trend_direction)
    term3 = multiply(0.5, rank(vwap_adjusted_trend, 2))

    # 组合因子
    factor = subtract(multiply(term1, term2), term3)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
