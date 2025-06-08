import inspect
import numpy as np
from operators import ts_rank, ts_delta, sign, ts_delay, adv, multiply, subtract, abs, ts_corr, ts_min

def factor_0272(data, **kwargs):
    """
    数学表达式: multiply(ts_rank(multiply(ts_delta(vwap, 2), sign(ts_delay(adv(vol, 10), 1)))), subtract(abs(ts_corr(close, vol, 10)), ts_min(ts_delta(returns, 3), 5)))
    中文描述: 本创新因子“AdaptiveImpactVolatility”旨在捕捉价格动量与成交量冲击之间的动态响应，并通过价格与量的协同关系和收益波动来适应性修正。该因子融合了参考因子 `factor_0190`、`factor_0148` 和 `factor_0205` 的部分思想，旨在发现那些在短期内价格变化和滞后成交量活跃度共同作用下，呈现特定模式的股票，并通过价量相关性与收益率波动的差异进行调整。与之前的因子改进相比，本次着重于构建一个能够反映市场“冲击响应”的因子，并解决评估反馈中指出的IC和IR不足的问题，通过更直接地衡量瞬时冲击和波动性，期望提升因子效果。

    **因子构成：**

    1.  **市场冲击响应信号 (左侧部分):**
        -   `ts_delta(vwap, 2)`: 计算过去2天VWAP的变化量，捕捉短期价格动量或冲击。较大的绝对值表示较大的价格冲击。
        -   `adv(vol, 10)`: 计算过去10天平均成交量，代表市场流动性或成交活跃度。
        -   `ts_delay(adv(vol, 10), 1)`: 将平均成交量滞后1天，以确保成交量是在价格冲击之前或同期发生，更强调其作为冲击“触发器”的作用。
        -   `sign(ts_delay(adv(vol, 10), 1))`: 取滞后平均成交量的符号，若为正则表示有成交量，若为负或零则无，这里主要用于确保乘积的方向性。
        -   `multiply(ts_delta(vwap, 2), sign(ts_delay(adv(vol, 10), 1)))`: 将短期价格冲击与滞后成交量方向相乘。这旨在识别价格在有活跃成交量的背景下发生的显著变化，捕捉“量价齐升/跌”或“量价背离”的初始信号。
        -   `ts_rank(..., 1)`: 对该乘积进行1天的时间序列排名。由于我们关注的是瞬时冲突的效果而非长周期趋势，因此使用1天的排名来突显近期信号的瞬时冲击排名效应。注意：`ts_rank` 至少需要d=1，因此这里设置d=1表示对当前数据进行排名。

    2.  **波动与协同修正项 (右侧部分):**
        -   `ts_corr(close, vol, 10)`: 计算收盘价与成交量在过去10天内的相关性。这衡量了短期内价量协同的强度。绝对值越大代表价量关系越紧密，无论是正相关还是负相关。
        -   `abs(ts_corr(close, vol, 10))`: 取价量相关性的绝对值，关注相关强度而不考虑方向。
        -   `ts_delta(returns, 3)`: 计算过去3天收益率的变化量，反映短期收益率的波动性。较大的绝对值表示更高的波动。
        -   `ts_min(ts_delta(returns, 3), 5)`: 计算过去5天内3日收益率变化量的最小值。这旨在捕捉收益率波动的极端低点，可能预示着短期波动风险的降低或反转。
        -   `subtract(abs(ts_corr(close, vol, 10)), ts_min(ts_delta(returns, 3), 5))`: 将价量相关性的绝对值减去收益率波动的最小值。期望是当价量协同强度高（绝对值大），而收益率波动极端低（最小值小，可能是负数，减去负数会变大）时，右侧项会变大。这可能意味着市场在一个相对稳定的环境中出现强协同，或者在经历低波动后出现信号。

    **创新性：**
    -   **冲击-响应机制捕捉：** 左侧部分通过将短期VWAP变化与滞后平均成交量结合，力图捕捉市场在“成交活跃”背景下的“瞬时价格冲击”效应，而非简单的动量或价量同步。`ts_rank(..., 1)` 的使用，强调了这种瞬时冲击的相对强度。
    -   **适应性波动修正：** 右侧修正项创新性地结合了“价量协同强度”（`abs(ts_corr)`）和“收益率波动底部”（`ts_min(ts_delta(returns, 3), 5)`）。这种组合旨在识别那些在“价量关系明确”的同时，“短期波动可能达到局部分化点”的股票。通过价量协同减去收益率波动的最小值，当波动处于低位时，右侧项的修正作用可能更明显，意味着在相对平静期出现的信号可能更稳定。
    -   **聚焦于“冲击”与“适应性”：** 因子名称和结构都围绕着“冲击”和“适应性修正”展开，试图在市场快速变化时提供更及时的信号，并避免过度受历史趋势的影响。同时，通过引入各种时序操作符，来动态适应市场变化。

    **应用场景：**
    -   **捕捉短期交易机会：** 因子值较高时，可能表示市场存在有效的短期冲击，且这种冲击在当前的市场波动背景下具有较高的价值，适合短期快进快出的策略。
    -   **识别市场效率：** 因子可以帮助识别那些价格对成交量变化响应迅速，且这种响应在波动率低点出现协同效应的股票，可能预示着市场效率较高，信息传递更快。
    -   **风险与机会的权衡：** 当因子值异常高或低时，可以作为进一步分析的信号，结合其他指标判断是异常风险还是超额收益机会。
    """

    # 左侧部分：市场冲击响应信号
    # 计算 ts_delta(vwap, 2)
    delta_vwap_2 = ts_delta(data['vwap'], 2)

    # 计算 adv(vol, 10)
    adv_vol_10 = adv(data['vol'], 10)

    # 计算 ts_delay(adv(vol, 10), 1)
    delayed_adv_vol = ts_delay(adv_vol_10, 1)

    # 计算 sign(ts_delay(adv(vol, 10), 1))
    sign_delayed_adv = sign(delayed_adv_vol)

    # 计算 multiply(ts_delta(vwap, 2), sign(ts_delay(adv(vol, 10), 1)))
    impact_signal = multiply(delta_vwap_2, sign_delayed_adv)

    # 计算 ts_rank(impact_signal, 1) - 注意：ts_rank d至少为1
    ranked_impact_signal = ts_rank(impact_signal, 1)

    # 右侧部分：波动与协同修正项
    # 计算 ts_corr(close, vol, 10)
    corr_close_vol = ts_corr(data['close'], data['vol'], 10)

    # 计算 abs(ts_corr(close, vol, 10))
    abs_corr_close_vol = abs(corr_close_vol)

    # 计算 ts_delta(returns, 3)
    delta_returns_3 = ts_delta(data['returns'], 3)

    # 计算 ts_min(ts_delta(returns, 3), 5)
    min_delta_returns = ts_min(delta_returns_3, 5)

    # 计算 subtract(abs_corr_close_vol, min_delta_returns)
    correction_term = subtract(abs_corr_close_vol, min_delta_returns)

    # 最终因子：multiply(ranked_impact_signal, correction_term)
    factor = multiply(ranked_impact_signal, correction_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
