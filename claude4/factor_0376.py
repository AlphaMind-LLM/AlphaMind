import inspect
import numpy as np
from operators import subtract, multiply, rank, signed_power, ts_delta, ts_std_dev, abs, ts_rank, ts_decay_linear, ts_corr, adv

def factor_0376(data, **kwargs):
    """
    数学表达式: multiply(subtract(rank(signed_power(ts_delta(vwap, 5), 2)), 0.5), subtract(1, ts_rank(ts_std_dev(abs(returns), 20), 10)), ts_rank(ts_decay_linear(ts_corr(close, adv(amount, 15), 10), 15), 5))
    中文描述: 创新因子VolWeightedPriceMomentumValue旨在捕捉股票的高质量价格动量、风险规避和基于价值基础的流动性认可。该因子融合了VWAP动量的强度与方向、市场对收益率波动的规避，以及收盘价与健康成交额相关的动态价值认可。其核心思想是识别那些在短期具有明确动量、风险相对较低且价值获得市场流动性支撑的优质股票。在上次因子的基础上，本因子通过整合VWAP动量和价格-成交额相关性，避免了与F#factor_0314#DEFAULT的高相关性，并提高了因子信号的纯度和稳定性。

    因子构成及创新点：
    该因子由三部分相乘构成：

    1.  **VWAP动量强度与方向（强化与创新）**：
        *   `subtract(rank(signed_power(ts_delta(vwap, 5), 2)), 0.5)`： 这一部分旨在捕捉交易成本驱动的价格动量。`ts_delta(vwap, 5)`计算过去5天VWAP的变化，`signed_power(x, 2)`放大其强度同时保留方向。对其进行排名并中心化（减去0.5），则能衡量这种动量的相对强度，并且保留了方向信息。这种方式相比简单地使用VWAP趋势，更能体现其动量的爆发力。

    2.  **波动率规避（沿用，并优化参数）**：
        *   `subtract(1, ts_rank(ts_std_dev(abs(returns), 20), 10))`： 沿用并优化了对波动率的规避。`ts_std_dev(abs(returns), 20)`计算过去20天绝对收益率的标准差，`ts_rank(..., 10)`对其进行10天的时序排名。用1减去这个排名，则表示规避高波动率的偏好。相比于参考因子0214，在均值回归部分采用了更侧重趋势的VWAP动量，但波动率规避的逻辑仍有效。

    3.  **动态价值认可度（创新）**：
        *   `ts_rank(ts_decay_linear(ts_corr(close, adv(amount, 15), 10), 15), 5)`： 这一部分是全新的创新点，旨在捕捉动态价值认可度。它计算了收盘价与15天平均成交额在10天窗口内的相关性，并对该相关性进行了15天的线性衰减，最后取5天的时序排名。这里的核心思想是通过收盘价与长期平均成交额的相关性，判断价格上涨是否伴随着健康的、受市场认可的成交量，即价格的价值基础是否得到流动性的支持。线性衰减赋予近期相关性更高权重，时序排名则关注相对变化，以筛选出价值正在被市场积极认可的股票。

    应用场景：
    1.  **趋势与价值平衡策略**：筛选具有强劲且健康的价格动量，同时风险可控，并获得市场价值认可的股票。
    2.  **高质量动量投资**：识别那些不仅仅是上涨，更是有流动性基础和风险效率的上涨。
    3.  **风险调整后的回报最大化**：因子倾向于选择在动量和价值维度上表现优异，同时避免高风险的资产。

    参数说明：
    - `vwap`：成交量加权平均价
    - `returns`：日收益率
    - `close`：收盘价
    - `amount`：成交额
    - `ts_delta(s, d)`：计算s与d天前s的差值
    - `signed_power(x, y)`：计算x的y次方，保留x的符号
    - `rank(x)`：对x进行横截面排序
    - `ts_std_dev(s, d)`：计算s在过去d天内的标准差
    - `abs(x)`：计算x的绝对值
    - `ts_rank(s, d)`：计算s在过去d天内的时序排名
    - `ts_corr(s1, s2, d)`：计算s1和s2在过去d天内的相关性
    - `adv(s, d)`：计算s在d天内的平均值
    - `ts_decay_linear(s, d)`：计算过去d天内s的线性衰减值
    - `subtract`, `multiply`, `add`, `divide`：减、乘、加、除运算符
    """

    # 1. VWAP动量强度与方向
    delta_vwap = ts_delta(data['vwap'], 5)
    signed_power_vwap = signed_power(delta_vwap, 2)
    ranked_signed_power_vwap = subtract(rank(signed_power_vwap), 0.5)

    # 2. 波动率规避
    abs_returns = abs(data['returns'])
    std_dev_abs_returns = ts_std_dev(abs_returns, 20)
    ts_rank_std_dev = ts_rank(std_dev_abs_returns, 10)
    vol_weight_part = subtract(1, ts_rank_std_dev)

    # 3. 动态价值认可度
    adv_amount_15 = adv(data['amount'], 15)
    corr_close_adv_amount = ts_corr(data['close'], adv_amount_15, 10)
    decay_linear_corr = ts_decay_linear(corr_close_adv_amount, 15)
    ts_rank_decay_linear_corr = ts_rank(decay_linear_corr, 5)

    # 最终因子表达式
    factor = multiply(ranked_signed_power_vwap, vol_weight_part, ts_rank_decay_linear_corr)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()