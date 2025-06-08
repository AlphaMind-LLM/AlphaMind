import inspect
import numpy as np
from Deepseekv3.operators import ts_corr, sign, ts_delta, rank, ts_decay_linear, ts_std_dev, multiply, add, subtract, divide

def factor_0337(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(vwap, ts_delta(close, 2), 15)) * (sign(ts_delta(vol, 5)) + rank(ts_delta(returns * close_to_vwap_ratio, 7)))) - ts_decay_linear(ts_std_dev(vwap, 30), 15)
    中文描述: 本因子旨在捕捉在相对稳定的市场波动中，由短期量价协同、资金流向和VWAP趋势强度共同驱动的趋势延续性。因子构建分为两部分：

    1. **趋势动量捕捉 (左侧)**:
       - `rank(ts_corr(vwap, ts_delta(close, 2), 15))`: 计算VWAP（成交量加权平均价）与过去2日收盘价变化的相关性，并在15天窗口内对其进行排名。这旨在捕捉价格涨跌与VWAP趋势的协同性。高相关性可能预示着价格趋势被VWAP（作为市场共识价格的代表）所确认，强化了趋势信号。
       - `sign(ts_delta(vol, 5))`: 计算过去5天成交量变化的符号。成交量持续扩张通常是趋势强劲的积极信号，而成交量萎缩则可能预示趋势减弱或反转。
       - `rank(ts_delta(returns * close_to_vwap_ratio, 7))`: 计算过去7天内，日收益率与(收盘价/VWAP)比值乘积的变化量，并对其进行排名。`close_to_vwap_ratio`代表了收盘价相对VWAP的偏离程度，结合收益率，可以衡量资金是推升价格偏离VWAP还是将其拉回，其变化量则反映了这种资金推动的强度和方向的动态。
       - 左侧三项的组合（相乘和相加）旨在构建一个综合的短期动量和资金流向指标，其中相关性和排名进一步强调了其相对市场其他股票的表现。

    2. **市场波动过滤 (右侧)**:
       - `ts_decay_linear(ts_std_dev(vwap, 30), 15)`: 计算过去30天VWAP的标准差，并进行15天的线性衰减。这意味着越近期的VWAP波动对衰减值贡献越大。VWAP的波动性代表了股票的平均交易价格的变动剧烈程度。我们期望在较低且稳定的波动环境中，趋势动量信号更为可靠。

    3. **因子合成与应用**:
       - 最终因子值为“趋势动量捕捉”部分减去“市场波动过滤”部分。因子值越高，表明股票在短期内拥有更强的趋势动量和资金推动，且其VWAP波动相对稳定。这预示着股价更有可能延续当前趋势。

    应用场景:
    1. **趋势跟踪策略**: 用于识别短期内具有较强趋势持续性和资金流入支持的股票，作为多头或空头持仓的信号。
    2. **风险管理**: 因子值过低可能提示趋势衰竭或市场混乱，有助于规避短期风险。
    3. **辅助选股**: 作为多因子模型中的一个动量因子，与其他描述市场不同维度的因子（如价值、质量）结合使用，提升选股效率和收益稳定性。
    """
    # 计算 close / vwap 比率
    close_to_vwap_ratio = divide(data['close'], data['vwap'].replace({0: np.nan}))
    
    # 左侧部分：趋势动量捕捉
    # VWAP与delta_close相关性排名 (借鉴 factor_0149 的量价协同)
    delta_close_2 = ts_delta(data['close'], 2)
    corr_vwap_delta_close = ts_corr(data['vwap'], delta_close_2, 15)
    rank_corr_vwap_delta_close = rank(corr_vwap_delta_close, rate=2)

    # 成交量变化方向 (借鉴 factor_0149)
    sign_delta_vol_5 = sign(ts_delta(data['vol'], 5))

    # returns * close_to_vwap_ratio 的变化量排名
    returns_x_close_to_vwap_ratio = multiply(data['returns'], close_to_vwap_ratio)
    delta_returns_x_close_to_vwap_ratio = ts_delta(returns_x_close_to_vwap_ratio, 7)
    rank_delta_returns_x_close_to_vwap_ratio = rank(delta_returns_x_close_to_vwap_ratio, rate=2)

    # 组合左侧部分
    left_term = multiply(rank_corr_vwap_delta_close, add(sign_delta_vol_5, rank_delta_returns_x_close_to_vwap_ratio))

    # 右侧部分：市场波动过滤 (借鉴 factor_0162 对波动率的处理)
    std_dev_vwap_30 = ts_std_dev(data['vwap'], 30)
    decay_linear_std_dev_vwap = ts_decay_linear(std_dev_vwap_30, 15)

    # 最终因子：左侧减去右侧
    factor = subtract(left_term, decay_linear_std_dev_vwap)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
