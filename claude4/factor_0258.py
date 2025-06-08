import inspect
import numpy as np
from operators import add, subtract, multiply, divide, rank, signed_power, ts_delta, ts_corr, ts_decay_linear, ts_scale, ts_std_dev, ts_rank

def factor_0258(data, **kwargs):
    """
    数学表达式: ((ts_scale(multiply(rank(ts_delta(close, 7)), signed_power(subtract(vwap, open), 2)))) + (rank(ts_corr(ts_decay_linear(returns, 15), vol, 10)))) / (1 + ts_std_dev(returns, 25))
    中文描述: 创新因子VolatilityAdjustedTrendReversal旨在捕捉融合了价格趋势、日内价格动能、量价关系以及波动率规避的市场信号。该因子由两大部分组成并进行波动率调整。第一部分结合短期价格趋势和日内动能：首先，计算过去7天收盘价变化的排名，并与VWAP减去开盘价的平方（保留符号以保留方向）的乘积，然后进行标准化，旨在捕捉强劲的短期趋势中伴随的日内价格异动。第二部分侧重于量价协同：计算过去15天收益率的线性衰减与成交量在过去10天内的相关性并进行排名，以此识别趋势中的量价配合。最后，整个因子值除以过去25天收益率的标准差加1，通过这种方式有效规避高波动性股票，确保选出的股票在具备潜在趋势反转或延续信号的同时，具备较低的风险特征。因子值越高，表明股票在短期内具有明显的趋势动能或反转潜力，且有健康的量价配合，同时波动率较低。该因子可以应用于：1. **短期趋势投资**：识别具有较强趋势且波动率适中的股票。2. **均值回归策略优化**：在捕捉价格超调时，结合成交量和波动率进行更安全的筛选。3. **量价分析加强策略**：通过量价相关性验证价格趋势的有效性。
    """

    # 第一部分：短期价格趋势与日内动能
    # 1. 计算 ts_delta(close, 7)
    delta_close_7 = ts_delta(data['close'], 7)

    # 2. 对 ts_delta(close, 7) 进行排名
    rank_delta_close_7 = rank(delta_close_7)

    # 3. 计算 (vwap - open)
    vwap_open_diff = subtract(data['vwap'], data['open'])

    # 4. 计算 signed_power(vwap - open, 2)
    signed_power_vwap_open = signed_power(vwap_open_diff, 2)

    # 5. 计算 multiply(rank(ts_delta(close, 7)), signed_power(subtract(vwap, open), 2))
    part1_numerator = multiply(rank_delta_close_7, signed_power_vwap_open)

    # 6. 计算 ts_scale(part1_numerator)
    part1 = ts_scale(part1_numerator)

    # 第二部分：量价协同
    # 7. 计算 ts_decay_linear(returns, 15)
    decay_returns_15 = ts_decay_linear(data['returns'], 15)

    # 8. 计算 ts_corr(decay_returns_15, vol, 10)
    corr_decay_vol_10 = ts_corr(decay_returns_15, data['vol'], 10)

    # 9. 对 ts_corr(decay_returns_15, vol, 10) 进行排名
    part2 = rank(corr_decay_vol_10)

    # 10. 计算分子部分：add(part1, part2)
    numerator = add(part1, part2)

    # 11. 计算 ts_std_dev(returns, 25)
    std_dev_returns_25 = ts_std_dev(data['returns'], 25)

    # 12. 计算分母部分：(1 + ts_std_dev(returns, 25))
    denominator = add(1, std_dev_returns_25)

    # 13. 最终因子值
    factor = divide(numerator, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()