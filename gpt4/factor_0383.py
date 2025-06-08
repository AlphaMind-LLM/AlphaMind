import inspect
import numpy as np
from operators import rank, ts_delay, ts_corr, ts_std_dev, ts_sum, adv, subtract, divide, multiply

def factor_0383(data, **kwargs):
    """
    数学表达式: ((rank(ts_corr(open - ts_delay(close, 1), vol, 5)) - rank(ts_std_dev(open - ts_delay(close, 1), 10))) * (ts_sum(vol, 3) / (adv(vol, 10) + 1e-6)))
    中文描述: 该创新性因子旨在捕捉开盘跳空缺口（当日开盘价与前一日收盘价之差）与成交量协同作用下的市场趋势和波动特征。它综合了开盘缺口与成交量的短期相关性排名、开盘缺口自身波动性的反向排名以及近期成交量的活跃程度。

    核心思想：
    1.  **开盘缺口与成交量相关性强化 (受 factor_0001 和 factor_0234 启发)**：
        -   借鉴 `factor_0001` 中对两个变量排名的相关性计算，以及 `factor_0234` 中对短期动量和量能验证的结合。本因子创新性地计算 'open - ts_delay(close, 1)' (开盘跳空缺口) 与 'vol' (成交量) 在过去5天内的相关性，并对该相关性进行排名。高排名意味着开盘缺口的大小或方向与成交量有更强的正向协同效应，即较大的开盘向上缺口伴随着高成交量，或较大的开盘向下缺口伴随着高成交量。
    2.  **开盘缺口波动性抑制 (受 factor_0039 和 previous_factor_feedback 启发)**：
        -   参考 `factor_0039` 中对波动率的负向排名处理，并结合上次反馈中对开盘跳空缺口波动性的考量。本因子计算过去10天开盘跳空缺口（`open - ts_delay(close, 1)`）的标准差，并对其进行排名。然后将第一部分的相关性排名减去此波动率排名。这种设计使得在开盘缺口与成交量相关性较高但开盘缺口自身波动性较低（排名靠前）时，因子值更大，增强了在相对稳定市场中的趋势信号可靠性。这可以被视为对趋势信号的“过滤”，去除高波动性带来的噪音。
    3.  **短期成交量活性验证 (受 factor_0234 和 previous_factor_feedback 启发)**：
        -   沿用 `factor_0234` 中对短期成交量与长期平均成交量的比值作为量能验证，也结合了上次反馈中的这一部分。本因子计算过去3天成交量总和与过去10天平均成交量的比值。高比值代表近期成交活跃，说明市场对当前价格行为的参与度高，验证了前两部分的信号可靠性。引入 `1e-6` 防止除零。

    具体计算逻辑：
    -   **开盘缺口与成交量短期相关性排名**：`rank(ts_corr(open - ts_delay(close, 1), vol, 5))`。捕捉开盘异动与成交量的同步性。
    -   **开盘缺口波动性排名**：`rank(ts_std_dev(open - ts_delay(close, 1), 10))`。衡量开盘缺口自身的稳定性。
    -   **稳定性加权趋势**：`(rank(ts_corr(open - ts_delay(close, 1), vol, 5)) - rank(ts_std_dev(open - ts_delay(close, 1), 10)))`。这部分旨在放大“相关性高且波动性低”的场景，使得信号更具鲁棒性。
    -   **成交量活跃度**：`(ts_sum(vol, 3) / (adv(vol, 10) + 1e-6))`。衡量近期成交量对信号的支撑强度。

    将“稳定性加权趋势”与“成交量活跃度”相乘，得到最终因子值。高因子值可能表示开盘缺口与成交量有较强的正向协同作用，且开盘方向变化相对稳定，同时近期成交量活跃。这可能预示着一个有资金支撑的、相对稳健的短期趋势。

    应用场景：
    1.  **趋势强化策略**：当因子值较高时，可能预示着股价在有成交量配合且相对稳定的开盘缺口趋势下，有持续性上涨或下跌的潜力（取决于开盘缺口方向）。
    2.  **短期反转或延续判断**：因子值结合开盘缺口方向，可用于判断短期趋势的延续性或潜在反转。
    3.  **量价配合信号**：因子值高低反映了量价之间的协同程度，有助于识别那些由真实市场行为驱动的价格变动。

    参数介绍：
    -   `ts_delay` 的周期：1，用于计算开盘跳空缺口。
    -   `ts_corr` 的周期：5，用于衡量开盘缺口与成交量的短期相关性。
    -   `ts_std_dev` 的周期：10，用于衡量开盘跳空缺口的波动性。
    -   `ts_sum` 的周期：3，用于计算短期成交量总和。
    -   `adv` 的周期：10，用于计算长期平均成交额。
    -   `1e-6`：用于防止分母为零的微小常数。
    """

    # 1. 计算开盘跳空缺口
    open_gap = subtract(data['open'], ts_delay(data['close'], 1))

    # 2. 计算开盘缺口与成交量的短期相关性
    corr_open_gap_vol = ts_corr(open_gap, data['vol'], 5)

    # 3. 对相关性进行排名
    rank_corr = rank(corr_open_gap_vol, rate=2)

    # 4. 计算开盘缺口的标准差
    std_dev_open_gap = ts_std_dev(open_gap, 10)

    # 5. 对标准差进行排名
    rank_std_dev = rank(std_dev_open_gap, rate=2)

    # 6. 计算稳定加权趋势信号 (相关性排名 - 标准差排名)
    stability_weighted_trend = subtract(rank_corr, rank_std_dev)

    # 7. 计算短期成交量总和
    short_term_vol_sum = ts_sum(data['vol'], 3)

    # 8. 计算长期平均成交量 (加一个微小常数防止除零)
    long_term_adv_vol = adv(data['vol'], 10)
    long_term_adv_vol_safe = np.add(long_term_adv_vol, 1e-6)

    # 9. 计算量能比
    volume_ratio = divide(short_term_vol_sum, long_term_adv_vol_safe)

    # 10. 最终因子值
    factor = multiply(stability_weighted_trend, volume_ratio)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
