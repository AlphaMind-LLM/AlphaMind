import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_decay_linear, ts_rank, ts_delta, ts_std_dev, adv, ts_scale, log, divide, subtract
import numpy as np
import pandas as pd

def factor_0239(data, **kwargs):
    """
    数学表达式: (ts_rank(ts_decay_linear(ts_corr(rank(ts_std_dev(vwap, 10)), rank(adv(vol, 90)), 15.0), 25.0), 10.0) - rank(ts_delta(log(close / open), 3.0))) * ts_scale(ts_skewness(returns, 10), 5))
    中文描述: 该因子旨在捕捉市场中的动量、流动性与波动率偏度相结合的多维效应。它通过以下步骤构成：
    1.  **VWAP标准差排名与长期流动性排名相关性衰减及排序：** 首先计算过去10天VWAP的标准差，并进行排名，以衡量短期价格波动剧烈程度。然后计算过去90天的平均成交量（adv），并进行排名，以代表长期流动性。接着计算这两者排名的相关性，并在15.0天窗口内进行计算。对这个相关性进行25.0天的线性衰减，最后对衰减后的值进行10.0天的时序排名。这部分捕捉了短期价格波动与长期流动性之间的关系，并通过衰减和排名平滑噪音，突出趋势。
    2.  **开盘收盘对数比值短期变化排名：** 计算收盘价与开盘价比值的对数，这可以反映日内涨跌幅的百分比变化，并降低价格自身量级的影响。然后计算该值在3.0天内的差分，并进行排名。这部分关注短期日内价格变动的趋势和强度。
    3.  **收益率偏度作为波动性调整：** 计算过去10天日收益率的偏度（Skewness），并进行5天的标准化。偏度是衡量收益率分布不对称性的指标，正偏度表示更多小幅亏损和大额盈利，负偏度则相反。引入偏度作为乘数，可以动态调整因子值，使得在市场收益率分布极端（正（负）偏态）时，因子信号可能被放大或缩小，以体现市场情绪和潜在风险。

    **核心逻辑：** 因子通过比较“短期价格波动与长期流动性”的协同效应与“日内价格变化”的趋势，并利用收益率分布的偏度进行加权。当短期价格波动与长期流动性呈现出某种强劲的同步（或背离）关系，而日内价格变化趋势相反时，并结合市场收益率分布的特性，可能预示着市场在特定情绪下的趋势反转或延续。例如，高因子值可能表示在流动性充足且短期波动加剧时，如果日内价格反向变动，且市场收益率呈现特定偏度（例如正偏度），可能暗示了潜在的上涨动能或反转机会。

    **应用场景：**
    *   **捕捉趋势反转或延续信号：** 结合价格波动、流动性和日内价格行为，识别潜在的市场转折点或现有趋势的确认。
    *   **量化选股：** 用于筛选出与市场情绪和流动性变化模式相符的股票。
    *   **风险管理：** 监测因子值的极端变化，结合收益率偏度，提前预警市场潜在的非对称风险或机会。
    """

    # Factor 1: VWAP标准差排名与长期流动性相关性衰减及排序
    # 计算过去10天VWAP的标准差，衡量短期价格波动剧烈程度
    vwap_std = ts_std_dev(data['vwap'], d=10)
    # 对VWAP标准差进行排名
    rank_vwap_std = rank(vwap_std)

    # 计算过去90天的平均成交量，代表长期流动性
    adv_90 = adv(data['vol'], d=90)
    # 对长期平均成交量进行排名
    rank_adv_90 = rank(adv_90)

    # 计算VWAP标准差排名与长期成交量排名之间的相关性
    corr_std_liquidity = ts_corr(rank_vwap_std, rank_adv_90, d=15.0)
    # 对相关性进行线性衰减
    decay_corr_std_liquidity = ts_decay_linear(corr_std_liquidity, d=25.0)
    # 对衰减后的相关性进行时序排名
    term1 = ts_rank(decay_corr_std_liquidity, d=10.0)

    # Factor 2: 开盘收盘对数比值短期变化排名
    # 计算收盘价与开盘价比值的对数
    log_close_open_ratio = log(divide(data['close'], data['open']))
    # 计算短期差分
    delta_log_ratio = ts_delta(log_close_open_ratio, d=3.0)
    # 对变化量进行排名
    term2 = rank(delta_log_ratio)

    # Factor 3: 收益率偏度作为波动性调整
    # 计算过去10天日收益率的偏度
    # ts_skewness 需要手动实现或确认 operators 中是否有类似功能
    # 这里假定有一个可用的 ts_skewness 或者自己实现一个简单的滚动偏度
    def calculate_rolling_skew(series, window):
        return series.rolling(window=window).skew()

    # 检查data['returns']是否为Series，否则根据需要调整
    if isinstance(data, pd.DataFrame):
        returns_series = data.loc[:, ('returns')]
    else:
        returns_series = data['returns'] # assumed data is a pd.Series

    # 确保每个symbol独立计算偏度
    if 'symbol' in data.index.names:
        ts_skew = data.groupby(level='symbol')['returns'].apply(lambda x: x.rolling(window=10).skew().droplevel('symbol'))
    else:
        ts_skew = returns_series.rolling(window=10).skew()

    # 将计算出的偏度赋值回data，以匹配索引
    data_with_skew = data.copy()
    data_with_skew['temp_skew'] = ts_skew
    # 对偏度进行标准化
    scaled_skewness = ts_scale(data_with_skew['temp_skew'], d=5)

    # 组合因子
    # 使用减法捕捉反向关系，乘以标准化偏度以动态调整
    factor = subtract(term1, term2).multiply(scaled_skewness)

    # 清理临时变量
    del data_with_skew['temp_skew']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
