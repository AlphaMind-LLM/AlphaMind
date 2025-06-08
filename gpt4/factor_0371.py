import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, adv, ts_decay_linear, ts_std_dev, subtract, multiply, signed_power, ts_rank, ts_min

def factor_0371(data, **kwargs):
    """
    数学表达式: multiply(rank(ts_decay_linear(ts_corr(ts_delta(vwap, 3), adv(vol, 20), 5), 10)), subtract(multiply(ts_rank(ts_std_dev(returns, 5), 5), signed_power(subtract(vwap, close), 2)), ts_rank(ts_min(ts_delta(close, 5), 5), 3)))
    中文描述: 本创新因子“AdaptiveVolatilityReversal”旨在捕捉市场中短期价格波动、量价协同与反转信号的综合动态，并引入更精细的量价背离和波动特征。它融合了参考因子中对VWAP变化的关注（factor_0068, factor_0272），成交量与价格的相关性（factor_0085, factor_0071, factor_0272），以及线性衰减和排名处理方式。相较于之前的尝试，本次改进着重于提升IC均值，通过更精细地捕捉价格波动与成交量活跃度之间的关系，并引入收益率波动率、VWAP与收盘价的偏离，以及极端价格反转信号，以期提供更稳健的选股信号。该因子由两部分乘积构成：

    **因子构成：**

    1.  **左侧部分（价格-成交量协同冲击排名）：**
        -   `ts_delta(vwap, 3)`: 计算过去3天VWAP的变化量，捕捉短期价格动量或冲击，参数3为VWAP变化的时间窗口，表示关注极短期内的价格趋势。
        -   `adv(vol, 20)`: 计算过去20天平均成交量，代表市场流动性和活跃度，参数20为平均成交量的窗口期，适中地反映了市场的活跃程度。
        -   `ts_corr(ts_delta(vwap, 3), adv(vol, 20), 5)`: 计算过去5天内，短期VWAP变化与平均成交量之间的相关性。这旨在识别价格变动是否伴随着成交量的积极配合，参数5为相关性计算的窗口，强调短期联动。
        -   `ts_decay_linear(..., 10)`: 对上述相关性进行10天的线性衰减平均，赋予近期数据更高的权重，强调短期趋势的延续，参数10为线性衰减的周期。
        -   `rank(...)`: 对衰减后的相关性进行横截面排名，将股票在该维度上的表现进行标准化。
        这部分旨在衡量短期内价格向特定方向移动时，是否有活跃成交量的支撑，并突出近期这种协同效应较强的股票。

    2.  **右侧部分（波动、价量背离与极值修正）：**
        -   `ts_std_dev(returns, 5)`: 计算过去5天收益率的标准差，用以衡量短期波动率，参数5为窗口期。
        -   `ts_rank(ts_std_dev(returns, 5), 5)`: 对短期的收益率标准差进行5天的时序排名，标准化波动率的相对强度。
        -   `subtract(vwap, close)`: 计算VWAP与收盘价的差值，反映短期内成交量加权平均价格与收盘价的偏离，这可能暗示市场共识与最终收盘水平的差异。
        -   `signed_power(subtract(vwap, close), 2)`: 对VWAP与收盘价差值的平方进行符号保留。这样可以放大偏差的幅度，并保留其方向性（VWAP高于收盘价或低于收盘价，虽然平方会去掉负号，但`signed_power`保留了原始符号，这里是放大偏差）。
        -   `multiply(ts_rank(ts_std_dev(returns, 5), 5), signed_power(subtract(vwap, close), 2))`: 将标准化波动率与价量偏离的平方相乘。这意味着当波动率高且VWAP与收盘价有较大偏离时，该项会放大，暗示市场可能处于高不确定性或情绪分歧状态。
        -   `ts_delta(close, 5)`: 计算过去5天收盘价的变化量。
        -   `ts_min(ts_delta(close, 5), 5)`: 计算过去5天内，5日收盘价变化量的最小值。这旨在捕捉短期价格下跌的极值，可能预示超卖。
        -   `ts_rank(ts_min(ts_delta(close, 5), 5), 3)`: 对该最小值进行3天的时序排名。这进一步标准化了超卖程度。
        -   `subtract(multiply(ts_rank(ts_std_dev(returns, 5), 5), signed_power(subtract(vwap, close), 2)), ts_rank(ts_min(ts_delta(close, 5), 5), 3))`: 最终的修正项。当标准化波动率与VWAP-close偏离乘积项较大，且同时超卖程度较低（排名靠后）时，该修正项的整体值会较大，从而提升因子值。反之，当超卖信号强劲时，该项会拉低因子值，以反映潜在的反转。
        这部分旨在引入波动率、价量偏离和极值反转的信号，对左侧的动量信号进行补充和修正，使得因子在判断当前价格动量时，同时考虑市场波动的健康程度和潜在的反转风险。

    **创新性：**
    -   **引入VWAP与收盘价的偏离作为波动辅助因子：** 创新性地使用`signed_power(subtract(vwap, close), 2)`来量化VWAP与收盘价之间的偏离及其影响，并保留其方向性。这捕捉了市场在特定交易日内的“共识成本”与“最终收盘价”之间的差距，放大了这种偏离的重要性。当此偏离与收益率波动率高结合时，可能预示着强烈的多空分歧或异常的市场行为。
    -   **多维度波动与反转的精细整合：** 因子通过结合收益率波动率、VWAP-close偏离和极端价格超卖信号，构建了一个更为复杂的判别机制。它不仅关注单一的波动或反转，而是将这些信息进行交叉验证和深度整合，使得信号更加稳健。
    -   **自适应的偏离放大与风险规避：** 左侧的量价协同动量与右侧的复杂修正项相结合。右侧修正项的乘积部分在波动率高且VWAP-close偏离大时，会显著放大信号；而减法部分通过超卖信号，在股价可能反转时对信号进行有效压制，实现了风险和机会的动态平衡。特别地，引入VWAP与收盘价的强偏离，可以捕获更细微的市场结构变化，从而弥补之前因子可能未能充分捕捉的市场异象。

    **应用场景：**
    -   **短期高质量动量与潜在反转机会混合策略：** 因子值较高时，可能表明股票在短期内存在健康的、有量价支持的价格动量，同时其波动特征（收益率波动、VWAP-close偏离）和价格极值（超卖情况）显示出潜在的健康趋势延续或即将反转的机会。尤其适用于捕捉那些在趋势延续中，但存在短期过度反应（如VWAP与收盘价偏离过大）后可能均值回归的场景。
    -   **复杂市场状态识别：** 因子可以帮助投资者识别那些在价格波动剧烈、成交量加权平均价与收盘价有显著差异的股票，并结合超卖信号判断是否出现交易机会，适用于对市场微观结构有兴趣的投资者。
    -   **风险控制下的信号筛选：** 通过右侧修正项对波动风险和超卖反转风险的考量，使得此因子在提供潜在收益的同时，也能在一定程度上规避或识别高风险情景。
    """

    # 左侧部分
    # ts_delta(vwap, 3)
    delta_vwap = ts_delta(data['vwap'], 3)

    # adv(vol, 20)
    adv_vol = adv(data['vol'], 20)

    # ts_corr(ts_delta(vwap, 3), adv(vol, 20), 5)
    corr_delta_vwap_adv_vol = ts_corr(delta_vwap, adv_vol, 5)

    # ts_decay_linear(ts_corr(ts_delta(vwap, 3), adv(vol, 20), 5), 10)
    decay_corr = ts_decay_linear(corr_delta_vwap_adv_vol, 10)

    # rank(...)
    left_part = rank(decay_corr)

    # 右侧部分
    # ts_std_dev(returns, 5)
    std_dev_returns = ts_std_dev(data['returns'], 5)

    # ts_rank(ts_std_dev(returns, 5), 5)
    rank_std_dev_returns = ts_rank(std_dev_returns, 5)

    # subtract(vwap, close)
    vwap_minus_close = subtract(data['vwap'], data['close'])

    # signed_power(subtract(vwap, close), 2)
    signed_power_vwap_close_delta = signed_power(vwap_minus_close, 2)
    
    # multiply(ts_rank(ts_std_dev(returns, 5), 5), signed_power(subtract(vwap, close), 2))
    vol_val_deviation_term = multiply(rank_std_dev_returns, signed_power_vwap_close_delta)

    # ts_delta(close, 5)
    delta_close = ts_delta(data['close'], 5)

    # ts_min(ts_delta(close, 5), 5)
    min_delta_close = ts_min(delta_close, 5)

    # ts_rank(ts_min(ts_delta(close, 5), 5), 3)
    rank_min_delta_close = ts_rank(min_delta_close, 3)

    # subtract(vol_val_deviation_term, rank_min_delta_close)
    right_part = subtract(vol_val_deviation_term, rank_min_delta_close)

    # 最终因子
    factor = multiply(left_part, right_part)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()