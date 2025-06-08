import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_rank, adv, ts_std_dev, divide, add, subtract, multiply, ts_decay_linear

def factor_0426(data, **kwargs):
    """
    数学表达式: divide(subtract(ts_rank(ts_corr(rank(close), rank(adv(vol, 10)), 7), 12), ts_rank(ts_decay_linear(divide(high + low + close, 3), 5), 10)), add(ts_std_dev(returns, 15), multiply(ts_rank(adv(vol, 20), 8), ts_rank(divide(vwap, close), 6))))
    中文描述: 本因子MomentumEfficiencyRatio旨在捕捉在量价协同与价格效率验证下的趋势动量。因子值越高，表明股票在短期内具有更强的、且由健康量能和良好交易效率支撑的上涨趋势。反之，因子值较低可能预示趋势强度不足或交易质量不佳。

    核心概念与组成：

    1.  量价协同动量（分子第一部分）：`ts_rank(ts_corr(rank(close), rank(adv(vol, 10)), 7), 12)`
        *   `rank(close)`: 计算每日收盘价的横截面排名，反映相对强度。
        *   `adv(vol, 10)`: 计算过去10日平均成交量，衡量短期流动性。
        *   `rank(adv(vol, 10))`: 计算短期平均成交量的横截面排名。
        *   `ts_corr(rank(close), rank(adv(vol, 10)), 7)`: 计算收盘价排名与短期平均成交量排名的7日时间序列相关性。高相关性（尤其在上涨趋势中）意味着量价齐升，趋势健康。
        *   `ts_rank(..., 12)`: 对上述相关性结果进行12日时间序列排名，进一步衡量量价协同效应的持续性和相对强度。这部分借鉴了factor_0067和factor_0091中对rank、ts_corr和ts_rank的使用，并调整了时间参数与adv的周期。

    2.  短期效率动量（分子第二部分）：`ts_rank(ts_decay_linear(divide(high + low + close, 3), 5), 10)`
        *   `divide(high + low + close, 3)`: 计算当日均价 `(high + low + close) / 3`，作为价格效率的代理。这是一种对价格的综合衡量，类似于VWAP但更简单。
        *   `ts_decay_linear(..., 5)`: 对均价进行5日线性衰减处理，给予近期价格更高的权重，反映短期价格趋势的变化。
        *   `ts_rank(..., 10)`: 对线性衰减后的均价进行10日时间序列排名，衡量短期价格动量的持续性和强度。这部分吸收了factor_0122中价格动量的思想，并加入了线性衰减和排名。

    3.  波动与流动性调节（分母）：`add(ts_std_dev(returns, 15), multiply(ts_rank(adv(vol, 20), 8), ts_rank(divide(vwap, close), 6)))`
        *   `ts_std_dev(returns, 15)`: 计算过去15日收益率标准差，衡量波动性。更高的波动性会增加分母，从而降低因子值，惩罚高风险股票。这是对factor_0122中波动率应用的延伸，但调整了时间窗口。
        *   `ts_rank(adv(vol, 20), 8)`: 计算过去20日平均成交量在8日内的时间序列排名，代表股票的长期流动性强度和其在时间上的相对活跃度。高排名表示流动性强劲且持续。
        *   `ts_rank(divide(vwap, close), 6)`: 计算成交量加权平均价与收盘价比值在6日内的时间序列排名。`vwap/close`比值是衡量交易效率和资金进出（如当日交易重心在盘中高位或低位）的重要指标。对其排名可以捕捉交易效率的相对强度和持续性。这部分借鉴了factor_0122中vwap/close ratio的利用。
        *   分母整体：结合收益率波动率、长期流动性强度和短期交易效率模式。分母越大，可能意味着波动性高，或流动性/交易效率表现不佳。分母用于对趋势动量进行风险和质量的调整。为避免除零，此处的`add`和`multiply`算子会处理潜在的NaN或inf，实际应用中建议确保输入数据处理得当以防止极端值。

    创新点：
    1.  **双重动量融合与差异化构建**：分子部分不仅考虑了传统的价格动量，更引入了“量价协同动量”，通过收盘价和成交量的排名相关性来判断趋势的健康度。同时，均价的线性衰减和排名，更侧重于短期价格效率的捕捉，使分子具备更丰富的价格-成交量协同信息，而非单一依赖价格趋势或量价比较。这与传统的均线交叉、绝对动量等因子形成差异。
    2.  **复合风险与效率过滤维度**：分母部分巧妙地结合了短期收益率波动性与长期流动性强度（adv的ts_rank），以及短期交易效率（vwap/close的ts_rank）。这使得因子不仅惩罚高风险，还在考虑交易的真实性和持续有效性。特别是将`adv`和`vwap/close`都进行`ts_rank`处理，再进行乘法组合来形成滤波，这在其他因子中较少见，旨在更全面地评估交易质量和风险。
    3.  **时间窗口的精细化匹配**：因子中的各个子组件使用了不同的时间窗口，例如`adv`的10日和20日，`ts_corr`的7日，`ts_rank`的5/6/8/10/12/15日。这种多样化的时间参数选择旨在捕捉市场在不同时间尺度上的特征，并将其有效地融合到一个因子中，提升了因子对多尺度市场信息的综合利用能力，以期发现更稳定、更具持续性的超额收益信号。
    """

    # 分子第一部分：量价协同动量
    rank_close = rank(data['close'])
    adv_vol_10 = adv(data['vol'], d=10)
    rank_adv_vol_10 = rank(adv_vol_10)
    ts_corr_rank = ts_corr(rank_close, rank_adv_vol_10, d=7)
    momentum_part1 = ts_rank(ts_corr_rank, d=12)

    # 分子第二部分：短期效率动量
    # 计算 (high + low + close) / 3
    avg_price = divide(add(data['high'], data['low'], data['close']), 3)
    decay_linear_avg_price = ts_decay_linear(avg_price, d=5)
    momentum_part2 = ts_rank(decay_linear_avg_price, d=10)

    # 分子：两者之差
    numerator = subtract(momentum_part1, momentum_part2)

    # 分母：波动与流动性/效率调节
    std_dev_returns = ts_std_dev(data['returns'], d=15)

    adv_vol_20 = adv(data['vol'], d=20)
    ts_rank_adv_vol_20 = ts_rank(adv_vol_20, d=8)

    vwap_div_close = divide(data['vwap'], data['close'])
    ts_rank_vwap_div_close = ts_rank(vwap_div_close, d=6)

    # 避免分母出现0或极小值，ts_rank和divide在极端情况下可能产生NaN或inf，最终add和multiply会处理这些。
    # 确保ts_rank_adv_vol_20和ts_rank_vwap_div_close不是NaN/Infinity
    # Numpy where可以用来处理NaN/inf，确保不会传播极端值
    ts_rank_adv_vol_20 = np.nan_to_num(ts_rank_adv_vol_20, nan=0.0, posinf=0.0, neginf=0.0)
    ts_rank_vwap_div_close = np.nan_to_num(ts_rank_vwap_div_close, nan=0.0, posinf=0.0, neginf=0.0)

    denominator_right_term = multiply(ts_rank_adv_vol_20, ts_rank_vwap_div_close)

    # 确保std_dev_returns不是NaN/Infinity
    std_dev_returns = np.nan_to_num(std_dev_returns, nan=0.0, posinf=0.0, neginf=0.0)
    
    denominator = add(std_dev_returns, denominator_right_term)

    # 避免最终因子计算出现除以零或无穷大的情况
    # 可以在这里添加一个小的常数，或在divide函数内部处理
    # 某些operators可能已经处理了NaN/Inf，但为了稳健性，可以在这里进行额外检查
    denominator[denominator == 0] = np.nan # 将0转换为NaN，避免除以0
    denominator = np.nan_to_num(denominator, nan=1e-6, posinf=1e-6, neginf=1e-6) # 将NaN/Inf替换为小常数

    factor = divide(numerator, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()