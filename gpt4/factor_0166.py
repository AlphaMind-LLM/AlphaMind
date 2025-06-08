import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_std_dev, add, multiply, s_log_1p, divide

def factor_0166(data, **kwargs):
    """
    数学表达式: rank(add(multiply(ts_corr(rank(vol), rank(total_mv), 10), -1), rank(ts_std_dev(s_log_1p(returns), 5) / ts_std_dev(close, 20))))
    中文描述: 该因子结合了成交量与总市值的相关性以及收益率波动率与价格波动率的比率。首先计算过去10天成交量排名与总市值排名的相关性，并取负值，以捕捉“聪明钱”即大资金（通常与大市值股票相关）在成交量上的行为趋势。如果相关性为负，可能意味着大市值股票的成交量排名较低，而小市值股票的成交量排名较高，这可能是资金流入小盘股的信号，反之亦然。其次，计算过去5天对数收益率的标准化波动率与过去20天收盘价标准化波动率的比值，衡量了近期收益率波动相对于长期价格波动的变化。最后，将这两个部分相加，并对结果进行排序。该因子试图捕捉市场中资金流向与市场波动性特征的结合，因子值较低可能预示着“聪明钱”正流入小盘高波动性股票，或近期市场波动性上升而价格波动性相对稳定，暗示潜在的超额收益机会。
    应用场景：
    1. 捕捉“聪明钱”：通过成交量与总市值排名的负相关性，可能识别出大资金对小市值股票的青睐，用于构建小盘股策略。
    2. 波动率变化预警：通过收益率波动率与价格波动率的比值，识别市场情绪和波动性结构的变化，用于风险控制或择时。
    3. 结合构建复合策略：将资金流向和波动率变化结合，形成更全面的市场判断，提高选股或择时准确性。
    """
    # 1. 计算 rank(vol)
    rank_vol = rank(data['vol'])
    # 2. 计算 rank(total_mv) - 使用total_mv替代adv等，因为更直接反映市值大小。
    rank_total_mv = rank(data['total_mv'])
    # 3. 计算 ts_corr(rank(vol), rank(total_mv), 10)，这里选择10天的相关性窗口，反映中短期资金动向
    corr_vol_total_mv = ts_corr(rank_vol, rank_total_mv, 10)
    # 4. 对相关性取负值
    negative_corr = multiply(corr_vol_total_mv, -1)

    # 5. 计算 s_log_1p(returns) - 对收益率进行带符号的对数变换，压缩数值范围，平滑异常值
    log_returns = s_log_1p(data['returns'])
    # 6. 计算 ts_std_dev(s_log_1p(returns), 5) - 短期收益率波动率，例如5天
    std_dev_log_returns_5d = ts_std_dev(log_returns, 5)
    # 7. 计算 ts_std_dev(close, 20) - 长期价格波动率，例如20天
    std_dev_close_20d = ts_std_dev(data['close'], 20)
    # 8. 计算 ts_std_dev(s_log_1p(returns), 5) / ts_std_dev(close, 20)
    volatility_ratio = divide(std_dev_log_returns_5d, std_dev_close_20d)
    # 9. 对波动率比值进行排序
    rank_volatility_ratio = rank(volatility_ratio)

    # 10. 将负相关性项和排序后的波动率比值项相加
    sum_components = add(negative_corr, rank_volatility_ratio)
    # 11. 对最终结果进行排序
    factor = rank(sum_components)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()