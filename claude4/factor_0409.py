import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, signed_power, subtract, ts_std_dev, ts_corr, ts_delta, add, adv, multiply, log

def factor_0409(data, **kwargs):
    """
    数学表达式: multiply(ts_rank(ts_decay_linear(signed_power(returns, 2), 10), 15), subtract(1, ts_rank(ts_std_dev(close, 20), 12)), ts_corr(ts_delta(add(close, log(vol)), 5), adv(amount, 60), 8))
    中文描述: 该因子旨在捕捉市场情绪的动态变化、价格波动的抑制以及资金流向与短期涨跌的协同效应。它综合了收益率的二次幂衰减动量、收盘价的波动性抑制和结合成交量对数的价格变化与长期成交额的相关性。因子值越高，可能预示着股票具有更积极的市场情绪、更稳定的价格表现和更健康的资金流入支撑。

    组成部分：
    1. 情绪弹性动量 (Sentiment Elasticity Momentum, SEM): ts_rank(ts_decay_linear(signed_power(returns, 2), 10), 15)。这部分通过计算过去10天收益率的二次幂（保留符号）并进行线性衰减加权，来放大近期情绪驱动的收益波动。与参考因子factor_0229中收益率的立方操作相比，二次幂能更平缓地捕捉涨跌幅，减少极端值的影响，同时线性衰减和排名（15天）保证了短期趋势的有效性和可比性。高排名表示强劲且持续的情绪驱动弹性。
    2. 价格波动抑制 (Price Volatility Suppression, PVS): subtract(1, ts_rank(ts_std_dev(close, 20), 12))。计算过去20天收盘价的标准差，并进行12天排名。然后用1减去该排名，旨在惩罚高波动性。收盘价的标准差直接反映了价格的日内或短期稳定性。较低的标准差意味着价格波动较小，可能预示着市场对该股票的预期相对稳定。高值表示价格波动性低，即趋势稳定。
    3. 资金流协同动量 (Capital Flow Synergy Momentum, CFSM): ts_corr(ts_delta(add(close, log(vol)), 5), adv(amount, 60), 8)。这部分是一个创新点，将过去5天 (收盘价 + 成交量对数) 的变化与过去60天平均成交额在过去8天内的相关性进行计算。与参考因子factor_0229直接使用成交量不同，这里使用对数处理后的成交量，可以平滑成交量中的极端值，使其对价格变化的影响更加内敛和稳定。将价格与对数化成交量的变化结合，可以更有效地反映实际市场行为的内在强度，并与长期流动性（60天平均成交额）建立联系。高正相关性意味着短期内价格和对数化成交量的协同活跃变化得到了中期健康流动性的支撑，这可能指示着更坚实的上涨基础和积极的市场情绪驱动。

    最终因子值为这三部分的乘积。因子值越高，表明股票在情绪弹性动量上更具方向性、收盘价表现更稳定，并且其价格与对数化成交量的联合变化得到了中期、健康的资金流入支持，预示着潜在的、更具可持续性的上涨或稳定表现。该因子可用于量化选股、趋势判断以及风险预警。
    """

    # Component 1: Sentiment Elasticity Momentum (SEM)
    # 使用returns的二次幂，相比参考因子factor_0229的三次幂，更平滑，减少极端值影响
    returns_squared = signed_power(data['returns'], 2)
    decayed_returns = ts_decay_linear(returns_squared, 10)
    sem = ts_rank(decayed_returns, 15)

    # Component 2: Price Volatility Suppression (PVS)
    # 使用close的std dev，相比参考因子factor_0229的vwap，更聚焦于收盘价本身的稳定性
    std_dev_close = ts_std_dev(data['close'], 20)
    ranked_std_dev_close = ts_rank(std_dev_close, 12)
    pvs = subtract(1, ranked_std_dev_close)

    # Component 3: Capital Flow Synergy Momentum (CFSM)
    # 创新点: 使用log(vol)来平滑成交量，使其对价格变化的影响更稳定；adv(amount)的时间窗口调整为60天，捕获中长期流动性
    close_plus_log_vol = add(data['close'], log(data['vol']))
    delta_close_plus_log_vol = ts_delta(close_plus_log_vol, 5)
    adv_amount = adv(data['amount'], 60)
    cfsm = ts_corr(delta_close_plus_log_vol, adv_amount, 8)

    # Final Factor Calculation
    factor = multiply(sem, pvs, cfsm)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
