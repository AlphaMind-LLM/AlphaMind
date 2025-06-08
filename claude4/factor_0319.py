import inspect
import numpy as np
import pandas as pd
from operators import rank, ts_decay_linear, sign, ts_delta, add, multiply, divide, ts_std_dev, abs, ts_corr, ts_rank, adv

def factor_0319(data, **kwargs):
    """
    数学表达式: divide(rank(ts_decay_linear(sign(ts_delta(add(multiply(close, 0.618), multiply(high, 0.382)), 3)), 5)), add(ts_std_dev(turnover_ratio, 20), abs(ts_corr(rank(open), ts_rank(adv(vol, 60), 10), 30))))
    中文描述: 该因子旨在捕捉价格动量与成交量稳定性的复合效应，特别着重于在不同市场条件下识别潜在的反转或趋势延续机会。因子创新性地结合了以下几个方面：
    1.  **价格动量与反转信号的加权整合**：分子部分首先计算收盘价和最高价的黄金分割比例加权价格（0.618*close + 0.382*high），旨在融合收盘价代表的日内趋势和最高价代表的日内强度。接着，计算该加权价格的3日差分的符号，提取其方向性，并对其进行5日线性衰减加权，赋予近期变化更大的权重。最后，对衰减后的结果进行排名，以捕捉其相对市场表现。
    2.  **交易活跃度和“聪明资金”稳定性的量化**：分母部分创新性地结合了换手率标准差和开盘价排名与长期成交额排名相关性的绝对值。
        *   `ts_std_dev(turnover_ratio, 20)`：衡量20日内换手率的波动性，反映市场交易活跃度的稳定性。较低的波动性可能暗示市场交易行为更趋于稳定或有序。
        *   `abs(ts_corr(rank(open), ts_rank(adv(vol, 60), 10), 30))`：这是一项极具创新性的度量，旨在捕捉“聪明资金”的影响。它计算了每日开盘价的排名与60日平均成交量在过去10日排名之间的30日相关性的绝对值。高相关性可能暗示开盘价所反映的市场情绪与长期成交活跃度（可能与大资金或机构行为相关）之间存在更强的关联性和稳定性。取绝对值是为了衡量关联强度，而非方向。
    3.  **综合信号的构建**：通过分子（价格动量与反转）除以分母（交易活跃度和“聪明资金”稳定性）的形式，该因子试图在价格动量之外，叠加市场深层次的交易结构信息。一个较高的因子值可能意味着：价格动量强劲且可能出现反转（分子较大），同时市场交易活跃度平稳且“聪明资金”行为与开盘价表现出较强的同步性（分母较小）。这可能预示着在相对稳定的市场环境下，由内部驱动的价格趋势或反转。相反，较低的因子值可能指示价格动量疲软或趋势延续，同时伴随着市场活跃度剧烈波动或“聪明资金”信号的紊乱。

    **应用场景**：
    *   **趋势反转与趋势跟踪结合**：该因子可以用于识别潜在的价格反转点或确认趋势的延续。当因子值在极端水平附近波动时，结合其他量价信息，可以辅助判断市场是否超买超卖，或者趋势是否即将转向。
    *   **高概率交易机会筛选**：筛选出价格动量明确，同时市场交易结构理性稳定的股票，以提高交易胜率。
    *   **机器学习特征工程**：作为一个综合性、多维度捕捉市场微观结构的特征，可以提升机器学习模型在预测股票收益或价格波动方面的能力。

    **参数介绍**：
    *   `d_delta_weighted_price`: 价格差分周期，影响价格动量的短期敏感度（默认值：3）。
    *   `d_decay_weighted_price`: 线性衰减周期，影响近期价格变化的权重（默认值：5）。
    *   `d_std_turnover`: 换手率标准差计算周期，衡量交易活跃度稳定性（默认值：20）。
    *   `d_adv_vol`: 平均成交量计算周期，反映长期成交活跃度（默认值：60）。
    *   `d_rank_adv`: 平均成交量排名周期，用于构建“聪明资金”稳定性指标（默认值：10）。
    *   `d_corr_open_adv`: 开盘价排名与成交量排名相关性计算周期，衡量“聪明资金”相关性强度及稳定性（默认值：30）。
    """

    # 参数设置，可配置
    d_delta_weighted_price = kwargs.get('d_delta_weighted_price', 3)
    d_decay_weighted_price = kwargs.get('d_decay_weighted_price', 5)
    d_std_turnover = kwargs.get('d_std_turnover', 20)
    d_adv_vol = kwargs.get('d_adv_vol', 60)
    d_rank_adv = kwargs.get('d_rank_adv', 10)
    d_corr_open_adv = kwargs.get('d_corr_open_adv', 30)

    # 分子部分：价格动量与反转信号
    # 1. 计算加权价格：(close * 0.618) + (high * 0.382)
    weighted_price = add(multiply(data['close'], 0.618), multiply(data['high'], 0.382))

    # 2. 计算加权价格的差分：ts_delta(weighted_price, d_delta_weighted_price)
    delta_weighted_price = ts_delta(weighted_price, d=d_delta_weighted_price)

    # 3. 计算差分结果的符号：sign(delta_weighted_price)
    sign_delta_weighted_price = sign(delta_weighted_price)

    # 4. 对符号序列进行线性衰减加权：ts_decay_linear(sign_delta_weighted_price, d_decay_weighted_price)
    decayed_sign_delta_weighted_price = ts_decay_linear(sign_delta_weighted_price, d=d_decay_weighted_price)

    # 5. 对衰减后的结果进行排名：rank(decayed_sign_delta_weighted_price)
    numerator = rank(decayed_sign_delta_weighted_price)

    # 分母部分：交易活跃度和“聪明资金”稳定性
    # 1. 换手率标准差：ts_std_dev(turnover_ratio, d_std_turnover)
    std_dev_turnover = ts_std_dev(data['turnover_ratio'], d=d_std_turnover)

    # 2. 开盘价排名：rank(open)
    rank_open_price = rank(data['open'])

    # 3. 长期平均成交额：adv(vol, d_adv_vol)
    long_term_adv_vol = adv(data['vol'], d=d_adv_vol)

    # 4. 长期平均成交额排名：ts_rank(long_term_adv_vol, d_rank_adv)
    rank_long_term_adv_vol = ts_rank(long_term_adv_vol, d=d_rank_adv)

    # 5. 开盘价排名与长期平均成交额排名的相关性：ts_corr(rank_open_price, rank_long_term_adv_vol, d_corr_open_adv)
    corr_open_adv_rank = ts_corr(rank_open_price, rank_long_term_adv_vol, d=d_corr_open_adv)

    # 6. 相关性的绝对值：abs(corr_open_adv_rank)
    abs_corr_open_adv_rank = abs(corr_open_adv_rank)

    # 7. 分母的最终计算：add(std_dev_turnover, abs_corr_open_adv_rank)
    denominator = add(std_dev_turnover, abs_corr_open_adv_rank)

    # 避免分母为零或接近零，进行处理
    # 将分母中接近零的值替换为NaN，或者用一个非常小的数避免除以零
    denominator = np.where(np.abs(denominator) < 1e-9, np.nan, denominator) 
    
    # 最终因子计算
    factor = divide(numerator, pd.Series(denominator, index=data.index, name='denominator'))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()