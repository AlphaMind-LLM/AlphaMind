import inspect
import numpy as np
import pandas as pd
from operators import rank, divide, multiply, subtract, ts_decay_linear, ts_rank, s_log_1p, ts_std_dev, add, ts_delta, ts_covariance, ts_corr, ts_sum

def factor_0260(data, **kwargs):
    """
    数学表达式: subtract(divide(rank(ts_decay_linear(ts_corr(ts_std_dev(vwap, 7), s_log_1p(vol), 9), 10)), rank(ts_std_dev(close, 20))), multiply(ts_rank(ts_covariance(ts_delta(high, 1), ts_delta(low, 3), 6), 9), (-1 * rank(ts_decay_linear(ts_corr(divide(add(high, low), 2), ts_sum(amount, 30), 12), 15)))))
    中文描述: 本因子旨在捕捉股票价格的波动规律、成交量与价格偏离的动态相关性，以及高低点变化趋势中蕴含的市场情绪和资金流向。其创新点在于结合了多个维度的数据进行交叉验证和非线性组合，以识别更深层次的市场微观结构。因子结构由两部分之差构成，其中第二部分是一个负值的乘积项。第一部分（减数）评估的是VWAP波动性与成交量对数线性衰减后的相关性排名与传统收盘价波动率排名的比值，旨在衡量市场情绪的稳定性和交易活跃度。具体数学表达是：divide(rank(ts_decay_linear(ts_corr(ts_std_dev(vwap, 7), s_log_1p(vol), 9), 10)), rank(ts_std_dev(close, 20)))。这个部分借鉴了factor_0252通过排名比值来权衡趋势与风险的思路，但更侧重于VWAP的波动性和成交量本身的动态关系，而非直接的价格趋势，旨在捕捉市场活跃度下的价格质量。第二部分（被减数）则是一个负值的乘积，它结合了短期高低价变化的协方差排名与经过线性衰减处理的日内中枢价和长期成交额总和的相关性排名。具体数学表达是：multiply(ts_rank(ts_covariance(ts_delta(high, 1), ts_delta(low, 3), 6), 9), (-1 * rank(ts_decay_linear(ts_corr(divide(add(high, low), 2), ts_sum(amount, 30), 12), 15))))。其中，高低价协方差参考了factor_0195中捕捉价格结构，尤其是反转信号的思路，结合了factor_0165中的短期价格变化方向，通过ts_delta(low, 3)而非ts_delta(low, 5)来捕捉更近期的低点变化。中枢价（(high+low)/2）与成交额总和的相关性部分则借鉴了factor_0251中对量价关系稳定性的考量，但使用了30日的成交额总和（反映更长期的资金参与度），同时对中枢价进行考量，增加了对价格重心引力的关注，并通过取负和线性衰减排名来强调其反向作用。通过将动态的波动性与成交量关系作为主要的趋势衡量，并用高低价结构与长期资金流的负相关性进行修正和确认，该因子旨在筛选出那些在波动中显现出稳定趋势，并伴随理性资金流入的股票。考虑到历史反馈中IC_IR较低的问题，本次因子在计算中枢价时显式地使用了 `divide(add(high, low), 2)`，确保了中枢价格的准确性，这可能有助于提高因子的稳定性和区分度。
    应用场景：
    1. **捕捉强劲动量和反转机会**：高因子值可能预示着股票具有健康的波动性-成交量互动模式，并且在高低点上没有即将反转的强烈信号，而长期资金也呈现出积极流入的态势。
    2. **风险规避**：异常低的因子值可能表明波动性混乱、成交量萎缩或高低点结构显示出潜在的下行风险。
    3. **多因子模型补充**：可作为现有动量、反转或量价类因子的补充，提供独特的视角，提升模型的鲁棒性。
    参数不固定，所有周期和权重均已预设。
    """

    # 第一部分：VWAP波动性与成交量对数线性衰减后的相关性排名与传统收盘价波动率排名的比值
    # ts_std_dev(vwap, 7)
    vwap_std = ts_std_dev(data['vwap'], 7)
    # s_log_1p(vol)
    log_vol = s_log_1p(data['vol'])
    # ts_corr(vwap_std, log_vol, 9)
    corr_vwap_vol = ts_corr(vwap_std, log_vol, 9)
    # ts_decay_linear(corr_vwap_vol, 10)
    decayed_corr_vwap_vol = ts_decay_linear(corr_vwap_vol, 10)
    # rank(decayed_corr_vwap_vol)
    rank_decayed_corr_vwap_vol = rank(decayed_corr_vwap_vol, rate=2)

    # ts_std_dev(close, 20)
    close_std = ts_std_dev(data['close'], 20)
    # rank(close_std)
    rank_close_std = rank(close_std, rate=2)

    # divide(rank_decayed_corr_vwap_vol, rank_close_std)
    part1 = pd.Series(np.nan, index=data.index)
    # 避免分母为零
    valid_indices_part1 = rank_close_std[rank_close_std != 0].index
    part1.loc[valid_indices_part1] = divide(rank_decayed_corr_vwap_vol.loc[valid_indices_part1], rank_close_std.loc[valid_indices_part1])

    # 第二部分：短期高低价变化的协方差排名 与 日内中枢价和长期成交额总和相关性排名的负值 的乘积
    # ts_delta(high, 1)
    delta_high = ts_delta(data['high'], 1)
    # ts_delta(low, 3)
    delta_low = ts_delta(data['low'], 3)
    # ts_covariance(delta_high, delta_low, 6)
    covariance_high_low = ts_covariance(delta_high, delta_low, 6)
    # ts_rank(covariance_high_low, 9)
    ts_rank_covariance = ts_rank(covariance_high_low, 9)

    # (high + low) / 2
    mid_price = divide(add(data['high'], data['low']), 2)
    # ts_sum(amount, 30)
    sum_amount = ts_sum(data['amount'], 30)
    # ts_corr(mid_price, sum_amount, 12)
    corr_mid_amount = ts_corr(mid_price, sum_amount, 12)
    # ts_decay_linear(corr_mid_amount, 15)
    decayed_corr_mid_amount = ts_decay_linear(corr_mid_amount, 15)
    # rank(decayed_corr_mid_amount)
    rank_decayed_corr_mid_amount = rank(decayed_corr_mid_amount, rate=2)
    # (-1 * rank_decayed_corr_mid_amount)
    neg_rank_decayed_corr_mid_amount = multiply(-1, rank_decayed_corr_mid_amount)

    # multiply(ts_rank_covariance, neg_rank_decayed_corr_mid_amount)
    part2 = multiply(ts_rank_covariance, neg_rank_decayed_corr_mid_amount)

    # 最终因子：两部分之差
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
