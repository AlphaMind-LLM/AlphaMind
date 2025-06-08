import inspect
import numpy as np
from operators import ts_rank, ts_delta, signed_power, ts_decay_linear, rank, ts_sum, multiply, subtract, divide, add

def factor_0417(data, **kwargs):
    """
    数学表达式: subtract(multiply(ts_rank(vwap, 20), signed_power(ts_delta(close, 5), 0.5)), divide(ts_decay_linear(rank(returns), 10), (add(ts_sum(vol, 5), 1e-6))))
    中文描述: 基于参考因子，本因子旨在捕捉价格趋势的稳定性与成交量的配合程度，并对短期波动进行修正。它融合了对成交量加权平均价（VWAP）的长期趋势排名、收盘价短期变化动量、收益率的线性衰减排名以及短期成交量总和的考量。通过综合这些指标，本因子试图识别那些在健康成交量支持下，价格重心稳定上升或下降，且收益动能持续的股票。

    核心思想：
    1.  **价格重心稳定性：** 借鉴 `factor_0083` 中对 `vwap` 的关注，通过 `ts_rank(vwap, 20)` 来衡量过去20天 `vwap` 在其历史范围内的相对位置。较高的排名意味着当前 `vwap` 处于相对高位，表明价格重心向上移动或保持稳定。这部分旨在捕捉长期价格趋势的稳定性，而不是短期突破。
    2.  **短期动量修正：** 借鉴 `factor_0083` 中对 `ts_delta` 和 `signed_power` 的使用，通过 `signed_power(ts_delta(close, 5), 0.5)` 来计算收盘价在过去5天内的变化量并进行非线性处理。这部分旨在捕捉短期价格动量，并用 `0.5` 次方减小极端波动的影响，更关注趋势的持续性而非爆发力。
    3.  **收益率衰减排名与成交量验证：** 借鉴 `factor_0336` 中对 `ts_decay_linear` 和 `rank(returns)` 的运用，以及 `factor_0234` 中对 `ts_sum(vol, 5)` 的使用，构建第二部分的修正项。`ts_decay_linear(rank(returns), 10)` 对过去10天每日收益率的排名进行线性衰减加权，赋予近期收益表现更高的权重，以捕捉近期收益的趋势。`ts_sum(vol, 5)` 计算过去5天的成交量总和，用于衡量短期市场活跃度。该部分用衰减收益排名除以短期成交量总和（加一个极小常数1e-6防止除0），作为对第一部分的修正。当衰减收益排名较高（预示近期收益趋势较好）但成交量相对较低时，修正项越大，**负向作用**越明显，表示这种趋势的可靠性有待商榷；反之，当收益趋势健康且成交量配合时，修正项相对较小，对主体的削弱作用较弱。

    具体计算逻辑：
    -   **主趋势与动量部分：** `ts_rank(vwap, 20)` 乘以 `signed_power(ts_delta(close, 5), 0.5)`。这部分因子值越大，表示价格重心越稳定向上，且短期动量积极。
    -   **修正项：** `ts_decay_linear(rank(returns), 10)` 除以 `(ts_sum(vol, 5) + 1e-6)`。这部分因子值越大，表示近期收益率排名靠前但成交量未充分放大，或者收益率排名较低但成交量放大，修正项会对其进行负向调整。
    -   **最终因子合成：** 主趋势与动量部分减去修正项。这样，只有在价格重心稳定（或趋势向上）、短期动量积极、且近期收益表现与成交量配合良好（或修正项较小）时，最终因子值才会显著。

    应用场景：
    1.  **趋势跟踪策略：** 识别那些具备稳定上升趋势，且动能得到量能合理支持的股票。
    2.  **量价共振筛选：** 筛选出价格表现与成交量活跃度相互印证的股票，避免“无量上涨”或“放量下跌”的陷阱。
    3.  **风险控制：** 当因子值下降，可能预示价格趋势稳定性减弱或成交量配合不佳，可作为减仓或观望的信号。

    参数介绍：
    -   `ts_rank(vwap, 20)`： `vwap` 排名周期为20天。
    -   `ts_delta(close, 5)`： `close` 变化周期为5天。
    -   `signed_power(..., 0.5)`： 对变化量进行0.5次方平滑。
    -   `ts_decay_linear(rank(returns), 10)`： `returns` 排名后线性衰减周期为10天。
    -   `ts_sum(vol, 5)`： `vol` 求和周期为5天。
    -   `1e-6`：防止除零的小常数。
    """

    # 主趋势与动量部分
    # 1. 计算 vwap 在过去20天的排名
    vwap_rank_20 = ts_rank(data['vwap'], 20)

    # 2. 计算 close 在过去5天的变化量
    close_delta_5 = ts_delta(data['close'], 5)

    # 3. 对 close 变化量进行符号保留的0.5次方处理
    close_delta_signed_power = signed_power(close_delta_5, 0.5)

    # 4. 主趋势与动量部分相乘
    main_term = multiply(vwap_rank_20, close_delta_signed_power)

    # 修正项
    # 1. 计算收益率的排名
    returns_rank = rank(data['returns'])

    # 2. 对收益率排名进行10日线性衰减
    returns_decay_linear = ts_decay_linear(returns_rank, 10)

    # 3. 计算过去5天的成交量总和，并加一个极小常数防止除零
    vol_sum_5 = add(ts_sum(data['vol'], 5), 1e-6)

    # 4. 修正项的分子除以分母
    adjustment_term = divide(returns_decay_linear, vol_sum_5)

    # 最终因子：主趋势与动量部分减去修正项
    factor = subtract(main_term, adjustment_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
