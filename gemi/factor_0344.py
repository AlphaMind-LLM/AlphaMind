import inspect
import numpy as np
import pandas as pd
from operators import ts_rank, ts_decay_linear, ts_corr, rank, ts_delta, ts_sum, abs, multiply, add, adv, subtract

def factor_0344(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_decay_linear(ts_corr(vwap, multiply(ts_delta(close, 2), vol), 5.0), 10.0))) + (ts_rank(ts_decay_linear(abs(ts_corr(rank(high), adv(amount, 30), 7.0)), 8.0), 4.0))
    中文描述: 该因子结合了成交量、价格动量和市场活跃度，旨在捕捉那些在价格动量与成交量趋势相关性减弱的同时，高价位与市场活跃度相关性存在特定模式的股票。左侧部分计算VWAP与价格变动乘以成交量的相关性，并进行线性衰减和逆序排名，捕捉可能是价格发现低效或反转信号。右侧部分计算最高价排名与月度平均成交额的相关性绝对值，进行线性衰减和排名，反映市场对高价行为的关注度及潜在风险。通过两者相加，试图识别出同时具备价格纠偏潜力、且在估值或关注度上展现特定风险特征的股票。
    参数解释:
    - `vwap`: 成交量加权平均价
    - `close`: 收盘价
    - `vol`: 成交量
    - `high`: 最高价
    - `amount`: 成交额
    - `ts_delta(close, 2)`: 2天内的收盘价变化
    - `ts_corr(A, B, d)`: A和B在d天内的相关性
    - `ts_decay_linear(X, d)`: X在d天内的线性衰减值
    - `rank(X)`: X的排名
    - `ts_rank(X, d)`: X在d天内的时序排名
    - `adv(amount, 30)`: 30天平均成交额
    - `abs(X)`: X的绝对值
    """

    # 左侧部分：成交量-价格动量相关性衰减与逆序排名
    # 1. 计算 2天内的收盘价变化 (ts_delta(close, 2))
    delta_close_2 = ts_delta(data['close'], 2)

    # 2. 计算 (ts_delta(close, 2) * vol)
    # 注意：这里需要确保 multiply 函数能够处理 DataFrame 和 Series 或两个 Series 的乘法，并进行正确的对齐
    # operators 库中的 multiply 函数通常假设输入是 Series，如果 delta_close_2 和 data['vol'] 类型不一致，需要进一步处理。
    # 假设 operators.multiply 可以正确处理 Series 之间的元素级乘法
    price_vol_momentum = multiply(delta_close_2, data['vol'])

    # 3. 计算 vwap 与 (ts_delta(close, 2) * vol) 在过去 5 天的相关性 (ts_corr)
    corr_vwap_momentum = ts_corr(data['vwap'], price_vol_momentum, 5.0)

    # 4. 对相关性进行 10 天的线性衰减 (ts_decay_linear)
    decay_corr_vwap_momentum = ts_decay_linear(corr_vwap_momentum, 10.0)

    # 5. 对衰减值进行排名并取负 (-1 * rank(...))
    # rank函数的rate参数通常用于指定排名方式，这里使用默认的百分比排名(rate=2)进行，然后取负。
    left_component = multiply(-1, rank(decay_corr_vwap_momentum, rate=2))

    # 右侧部分：高价与市场活跃度相关性绝对值的衰减和时序排名
    # 1. 计算 high 的排名
    rank_high_val = rank(data['high'], rate=2)

    # 2. 计算 30 天平均成交额 (adv(amount, 30))
    adv_amount_30 = adv(data['amount'], 30)

    # 3. 计算 rank(high) 与 adv(amount, 30) 在过去 7 天的相关性 (ts_corr)
    corr_high_adv = ts_corr(rank_high_val, adv_amount_30, 7.0)

    # 4. 计算相关性的绝对值 (abs())
    abs_corr_high_adv = abs(corr_high_adv)

    # 5. 对绝对值进行 8 天的线性衰减 (ts_decay_linear)
    decay_abs_corr_high_adv = ts_decay_linear(abs_corr_high_adv, 8.0)

    # 6. 对衰减值进行 4 天的时序排名 (ts_rank)
    right_component = ts_rank(decay_abs_corr_high_adv, 4.0)

    # 最终因子值：左右两部分的和
    factor = add(left_component, right_component)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()