import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_std_dev, add, multiply, s_log_1p, divide, ts_delay, ts_rank

def factor_0216(data, **kwargs):
    """
    数学表达式: rank(add(multiply(ts_corr(rank(vol), ts_rank(s_log_1p(vwap / ts_delay(vwap, 2)), 10), 15), -1), rank(divide(ts_std_dev(returns, 5), ts_std_dev(close, 20))))) 
    中文描述: 本因子旨在捕捉市场中的“聪明钱”流动方向与价格波动的非线性关系。它结合了成交量的相对排名、VWAP变化率的时间序列排名相关性，以及收益率波动和收盘价波动的比率。  

核心思想：  
1. `ts_corr(rank(vol), ts_rank(s_log_1p(vwap / ts_delay(vwap, 2)), 10), 15)`：这一部分用于衡量成交量的相对变化与VWAP变动趋势的相关性。`rank(vol)`捕捉了成交量在所有股票中的相对活跃度。`s_log_1p(vwap / ts_delay(vwap, 2))`计算了VWAP在两天内的相对变化率，并进行了符号对数变换以平滑异常值，然后`ts_rank`进一步捕捉了这种变化率的时间序列排名。通过计算这两者的15天相关性，我们试图识别市场是否在高成交量下伴随着VWAP的积极或消极趋势。取负号是为了让负相关性（高成交量伴随VWAP下降或VWAP下降伴随高成交量）产生较大的因子值，暗示潜在的超跌或反转机会。
2. `rank(divide(ts_std_dev(returns, 5), ts_std_dev(close, 20)))`：这一部分衡量的是短期收益率波动（5天）相对于长期价格波动（20天）的相对强度，并进行排名。我们预期，当短期收益率波动率相对长期价格波动率较小，且其排名靠前时，可能意味着市场趋于稳定或熊市后期，下跌动能减弱。

最终因子值是上述两部分的加总后进行排名。  

应用场景：  
1. **反转策略**：因子值较低（负相关项贡献较大，即高成交量伴随VWAP负向趋势，同时短期波动率相对较低时）可能预示着股票超跌，存在短期反转机会。
2. **市场情绪监控**：通过成交量相对排名与VWAP趋势的结合，可以更好地理解资金在不同市值股票上的活跃程度和价格驱动力。
3. **风险量化**：短期和长期波动率的比值，以及整体因子的排名，有助于评估股票的潜在风险和稳定性。
    """

    # Component 1: Volume Rank & VWAP Change Rank Correlation (with negative sign)
    # Calculate rank of volume
    rank_vol = rank(data['vol'])

    # Calculate 2-day VWAP change ratio, apply s_log_1p, and then ts_rank over 10 days
    vwap_change_ratio = divide(data['vwap'], ts_delay(data['vwap'], 2))
    log_1p_vwap_change = s_log_1p(vwap_change_ratio)
    ts_rank_vwap_change = ts_rank(log_1p_vwap_change, 10)

    # Calculate 15-day time-series correlation between rank_vol and ts_rank_vwap_change
    corr_vol_vwap_change = ts_corr(rank_vol, ts_rank_vwap_change, 15)

    # Multiply by -1 to reverse the correlation effect
    term_1 = multiply(corr_vol_vwap_change, -1)

    # Component 2: Ranked Ratio of Short-term Returns Volatility to Long-term Close Price Volatility
    # Calculate 5-day standard deviation of returns
    std_dev_returns_5d = ts_std_dev(data['returns'], 5)

    # Calculate 20-day standard deviation of close price
    std_dev_close_20d = ts_std_dev(data['close'], 20);

    # Calculate the ratio and rank it
    volatility_ratio = divide(std_dev_returns_5d, std_dev_close_20d)
    term_2 = rank(volatility_ratio)

    # Combine the two terms by adding them
    combined_terms = add(term_1, term_2)

    # Final factor by ranking the combined terms
    factor = rank(combined_terms)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
