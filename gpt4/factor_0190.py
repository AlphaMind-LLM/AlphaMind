import inspect
import pandas as pd
from operators import ts_rank, ts_corr, ts_delta, ts_sum, adv, multiply, ts_decay_linear, sign

def factor_0190(data, **kwargs):
    """
    数学表达式: ts_rank(multiply(ts_corr(ts_delta(high, 1), ts_sum(adv(vol, 10), 5), 7.5), ts_decay_linear(sign(ts_delta(vwap, 2)), 8.5)), 15)
    中文描述: 本创新因子“PriceMomentumVolatilityFusion”旨在捕捉价格动量与市场流动性波动的协同作用，并通过引入VWAP的趋势信号进行修正。因子结合了价格最高价的日变化作为瞬时动量信号，过去10天平均成交额的5天总和作为市场流动性活跃度指标。然后计算这两者在7.5天窗口内的相关性，以衡量价格动量与资金流动的短期关联性。同时，因子还引入了VWAP在2天内的变化方向，并进行8.5天线性衰减，这部分旨在捕捉市场情绪的短期趋势和一致性。最终，将价格动量-流动性相关性与VWAP方向信号的衰减结果相乘，并对最终结果进行15天排名。该因子可以应用于：1. 短期趋势预测：当因子值较高时，可能表示价格动量与流动性协同，VWAP趋势一致，预示短期上涨趋势的延续或加强。2. 市场异动捕捉：因子值的剧烈变化可能预示潜在的异常交易活动或市场情绪的快速转变。3. 风险管理：通过监测因子值，可以识别短期内市场可能出现的超买或超卖情况，辅助进行风险控制。4. 作为多因子模型的输入，与其他因子结合使用以提高预测准确性。
    """

    # 1. 计算 ts_delta(high, 1) - 最高价的日变化
    delta_high = ts_delta(data['high'], 1)

    # 2. 计算 adv(vol, 10) - 过去10天平均成交额
    adv_10 = adv(data['vol'], 10)

    # 3. 计算 ts_sum(adv(vol, 10), 5) - adv_10的5日总和
    sum_adv_10_5 = ts_sum(adv_10, 5)

    # 4. 计算 ts_corr(delta_high, sum_adv_10_5, 7.5) - 最高价变化与平均成交额总和的7.5天相关性
    corr_price_vol = ts_corr(delta_high, sum_adv_10_5, 7.5)

    # 5. 计算 ts_delta(vwap, 2) - VWAP的2日变化
    delta_vwap_2 = ts_delta(data['vwap'], 2)

    # 6. 计算 sign(ts_delta(vwap, 2)) - VWAP的2日变化方向
    sign_vwap_delta = sign(delta_vwap_2)

    # 7. 计算 ts_decay_linear(sign_vwap_delta, 8.5) - VWAP方向的线性衰减
    decay_linear_vwap = ts_decay_linear(sign_vwap_delta, 8.5)

    # 8. 计算 multiply(corr_price_vol, decay_linear_vwap) - 价格-成交量相关性与VWAP衰减结果的乘积
    product_term = multiply(corr_price_vol, decay_linear_vwap)

    # 9. 计算 ts_rank(product_term, 15) - 最终结果的15天排名
    factor = ts_rank(product_term, 15)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()