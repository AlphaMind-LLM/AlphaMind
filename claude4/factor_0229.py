import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, signed_power, subtract, ts_std_dev, ts_corr, ts_delta, add, adv, multiply

def factor_0229(data, **kwargs):
    """
    数学表达式: multiply(ts_rank(ts_decay_linear(signed_power(returns, 3), 15), 18), subtract(1, ts_rank(ts_std_dev(vwap, 22), 15)), ts_corr(ts_delta(add(close, vol), 6), adv(amount, 90), 10))
    中文描述: 该因子旨在识别具有经过波动率调整后强劲动量、且资金流与价格趋势强协同的股票。它结合了高阶收益动量、成交量加权平均价的波动抑制，以及考量成交量与价格变化关联性的长期流动性指标，以捕捉更稳健的市场机会。因子值越高，表示股票在收益弹性、价格稳定性和资金流动性表现上越优。

    组成部分：
    1. 高阶收益弹性动量（GELM）：ts_rank(ts_decay_linear(signed_power(returns, 3), 15), 18)。这部分首先计算过去15天收益率的立方（保留符号）并进行线性衰减加权，以放大近期强劲的收益方向性趋势。立方操作能够更敏感地捕捉到超常收益变动，而线性衰减和排名（18天）则保证了其短期有效性和跨资产可比性。高排名表示强劲且持续的收益弹性。
    2. VWAP波动抑制（VWIS）：subtract(1, ts_rank(ts_std_dev(vwap, 22), 15))。计算过去22天VWAP的标准差，并进行15天排名。然后用1减去该排名，旨在惩罚高波动性VWAP。VWAP的标准差反映了单位成交量平均价格的稳定性。较低的标准差意味着加权平均成交价格更稳定，可能预示着资金流入或流出的节奏更为有序。高值表示VWAP波动性低，即资金趋势稳定。
    3. 趋势-成交量关联性与长期流动性协同（TAVLCS）：ts_corr(ts_delta(add(close, vol), 6), adv(amount, 90), 10)。这部分进行了创新，将过去6天 (收盘价 + 成交量) 的变化与过去90天平均成交额在过去10天内的相关性进行计算。传统的因子往往只关注价格或量，这里尝试将价格和成交量结合起来反映短期内的实际市场行为强度，并与长期平均成交额（作为长期流动性指标）建立联系。高正相关性意味着短期内价格和成交量的活跃变化得到了长期健康流动性的支撑，可能指示着更坚实的上涨基础。

    最终因子值为这三部分的乘积。因子值越高，表明股票在收益弹性动量上更具方向性、VWAP表现更稳定，并且其价格与成交量的联合变化得到了长期、健康的资金流入支持，预示着潜在的、更具可持续性的上涨。

    应用场景：
    1. 优选策略：识别并投资那些具备强劲且风险适应性动量、同时伴有稳定资金支持的股票，以获取超额收益，尤其适用于追求稳健增长的投资者。
    2. 早期信号捕捉：因子值由负转正或持续增长，可能预示着股票基本面或市场情绪的改善，可作为早期买入信号。
    3. 风险管理与规避：因子值较低或显著下降的股票，可能表明动量减弱、波动增加或资金流出，有助于避免陷入表现不佳的标的，尤其关注VWAP波动明显增加的股票。
    """

    # Component 1: High-order Yield Elasticity Momentum (GELM)
    returns_cubed = signed_power(data['returns'], 3)
    decayed_returns = ts_decay_linear(returns_cubed, 15)
    gelm = ts_rank(decayed_returns, 18)

    # Component 2: VWAP Volatility Suppression (VWIS)
    std_dev_vwap = ts_std_dev(data['vwap'], 22)
    ranked_std_dev_vwap = ts_rank(std_dev_vwap, 15)
    vwis = subtract(1, ranked_std_dev_vwap)

    # Component 3: Trend-Volume Association and Long-term Liquidity Synergy (TAVLCS)
    close_plus_vol = add(data['close'], data['vol'])
    delta_close_plus_vol = ts_delta(close_plus_vol, 6)
    adv_amount = adv(data['amount'], 90)
    tavlcs = ts_corr(delta_close_plus_vol, adv_amount, 10)

    # Final Factor Calculation
    factor = multiply(gelm, vwis, tavlcs)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()