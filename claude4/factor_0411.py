import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_corr, ts_sum, ts_std_dev, sign, ts_delta, multiply, divide, add

def factor_0411(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_decay_linear(ts_corr(returns, vwap, 10), 15))) * ((ts_sum(vol, 5) / ts_std_dev(close, 20)) + sign(ts_delta(total_mv, 10)))
    中文描述: DynamicTrendStrengthFactor旨在捕捉在价格波动剧烈和成交量活跃背景下的短期趋势强度及可能的反转信号，并结合市值变化进行验证。该因子通过对收益率和成交量加权平均价(VWAP)相关性进行线性衰减排名来衡量趋势的持续性和稳定性，低相关性（特别是负相关）可能预示着趋势的减弱或反转。同时，因子通过近期成交量与收盘价标准差的比值来衡量市场活跃度下的波动强度，并结合市值变化的方向来确认资金流向和市场认可度。高因子值可能预示着股票具有较强的趋势持续性或潜在的积极反转信号，尤其是在有资金支持和波动性配合的情况下。

    创新点:
    - 结构创新：将因子分为趋势识别与量价动能验证两部分，并进行乘法组合。趋势识别部分强调了收益率与VWAP的长期平滑相关性来判断趋势的稳定或反转，量价动能验证部分则结合短期成交量、长期波动率以及市值变化，更全面地捕捉了市场动态。
    - 逻辑创新：
      1. 利用 `ts_decay_linear(ts_corr(returns, vwap, 10), 15)` 来识别趋势。`ts_corr(returns, vwap, 10)`衡量收益率和VWAP在短期内的同步性，这能反映价格效率和交易活跃度下的趋势一致性。再通过`ts_decay_linear`赋予近期相关性更大的权重，并取负排名，使得低相关性（可能预示趋势不稳定或反转）的股票获得更高的分数。
      2. 引入 `(ts_sum(vol, 5) / ts_std_dev(close, 20))`：该部分将短期成交量总和与长期价格波动率标准差相结合。高成交量与低波动率的比值可能预示着在资金活跃的情况下，价格走势相对稳定，趋势更有可能持续或出现强反转。这避免了单纯高波动可能带来的噪音。
      3. 结合 `sign(ts_delta(total_mv, 10))`：引入市值变化的方向，市值增加表示公司基本面或市场情绪有积极变化，从而为股价的趋势强度或反转提供基本面验证，而非仅依赖价格和量价信号。

    应用场景:
    1. 趋势跟踪与反转策略：因子值高可能指向具有强向上趋势的股票，或即将从跌势中反转的股票，尤其适用于中短期的交易策略。
    2. 资金流向与动量结合：通过成交量和市值变化，辅助判断市场资金对股票的认可程度及其对未来趋势的影响。
    3. 辅助风险管理：识别市场中可能因趋势强劲而继续上涨的股票，或监测潜在的反转点以调整持仓。
    """

    # ---- 趋势识别部分 (Left Term) ----
    # 1. 计算 returns 和 vwap 在过去10天内的相关性
    corr_returns_vwap = ts_corr(data['returns'], data['vwap'], 10)

    # 2. 对相关性结果进行15天线性衰减
    decayed_corr = ts_decay_linear(corr_returns_vwap, 15)

    # 3. 对衰减后的结果进行排名并取负，使得低相关性（趋势不稳定或反转）的股票获得更高的分数
    left_term = multiply(-1, rank(decayed_corr))

    # ---- 量价动能验证部分 (Right Term) ----
    # 1. 计算过去5天成交量总和
    sum_vol_5 = ts_sum(data['vol'], 5)

    # 2. 计算过去20天收盘价的标准差
    std_dev_close_20 = ts_std_dev(data['close'], 20)

    # 避免除以零或接近零的情况
    std_dev_close_20 = np.where(std_dev_close_20 == 0, np.nan, std_dev_close_20)

    # 3. 计算短期成交量与长期波动率的比值
    vol_std_ratio = divide(sum_vol_5, std_dev_close_20)

    # 4. 计算过去10天总市值变化量的符号
    sign_delta_total_mv_10 = sign(ts_delta(data['total_mv'], 10))

    # 5. 将比值和市值变化符号相加
    right_term = add(vol_std_ratio, sign_delta_total_mv_10)

    # ---- 因子最终计算 ----
    # 乘法组合：趋势识别与量价动能验证
    factor = multiply(left_term, right_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
