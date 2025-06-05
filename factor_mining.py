import importlib
import os
import random
import json
import re

import numpy as np
from typing import List, Dict, Tuple
import openai
from sentence_transformers import SentenceTransformer
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import logging

from factor_analyzer import FactorAnalyzer


class FactorMiningSystem:
    def __init__(self,
                 config: Dict,
                 openrouter_api_key: str,
                 factor_dir: str = "alpha_101",
                 rag_dir: str = "rag"):
        self.config = config
        self.openai_client = openai.OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=openrouter_api_key
        )

        self.factor_dir = factor_dir
        self.rag_dir = rag_dir
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.factor_analyzer = FactorAnalyzer()

        # 初始化embedding数据库
        self.chunks_embeddings = None
        self.chunks_text = None
        self.initialize_rag()
        self.factor_library_df = None
        self.initialize_factor_library()

    def initialize_factor_library(self):
        """初始化因子库DataFrame"""
        # 读取所有现有因子并计算结果
        all_factors = {}
        py_file = [f for f in os.listdir(self.factor_dir) if f.startswith('factor')]
        for f in py_file[:]:
            module_path = f"alpha_101.{f[:-3]}"
            module = importlib.import_module(module_path)
            if hasattr(module, f[:-3]):
                func = getattr(module, f[:-3])
                df = self.factor_analyzer.calculate_factor(func)
                #print(self.factor_analyzer.ic(df=df, x_col=f"F#{f[:-3]}#DEFAULT"))
                factor_col=f"F#{f[:-3]}#DEFAULT"
                if factor_col in df.columns:
                    all_factors[factor_col] = df[factor_col]


        # 创建因子库DataFrame
        if all_factors:
            self.factor_library_df = pd.DataFrame(all_factors)
            self.factor_library_df['dt'] = df['dt']
            self.factor_library_df['n1b'] = df['n1b']
            self.factor_library_df['symbol'] = df['symbol']

        else:
            # 如果是空的因子库，创建只有索引的DataFrame
            self.factor_library_df = pd.DataFrame(columns=['dt', 'symbol'])



    def calculate_correlation_matrix(self, factor_name) -> pd.Series:
        """计算新因子与因子库中所有因子的相关性"""
        if self.factor_library_df.empty:
            return pd.Series()

        correlations = {}


        # 计算与每个已有因子的相关性
        cols=[f for f in self.factor_library_df.columns if f.startswith('F#')]
        for col in cols:
            if col not in ['dt', 'symbol',factor_name]:
                corr = self.factor_library_df[factor_name].corr(self.factor_library_df[col])
                correlations[col] = corr

        return pd.Series(correlations)

    def evaluate_factor(self, factor_name) -> Tuple[bool, Dict]:
        """评估因子的IC和相关性"""
        x_col = f"F#{factor_name}#DEFAULT"


        try:

            df=self.factor_library_df.copy()
            # 计算IC
            ic_stats = self.factor_analyzer.ic(df, y_col='n1b', x_col=x_col)



            # 计算与现有因子的相关性
            correlations = self.calculate_correlation_matrix(x_col)
            max_abs_corr = abs(correlations).max() if not correlations.empty else 0

            # 记录相关性统计信息
            corr_stats = {
                'max_abs_corr': max_abs_corr,
                'max_corr_factor': correlations.abs().idxmax() if not correlations.empty else None,
                'all_correlations': correlations.to_dict()
            }

            # 检查是否满足阈值要求
            ic_pass = abs(ic_stats['ic_mean']) > self.config['ic_threshold']
            corr_pass = abs(max_abs_corr) < self.config['correlation_threshold']

            return ic_pass and corr_pass, {'ic': ic_stats, 'correlation': corr_stats}
        except Exception as e:
            return False, {'ic': None, 'correlation': None}

    def save_factor(self, factor: Dict,n):
        """保存成功的因子并更新因子库"""
        # 获取下一个可用的因子编号
        try:
            next_num = n
            factor_name = f"factor_{next_num:04d}"

            # 修改函数内容中的函数名
            factor_func_content = factor['factor_func']

            # 使用正则表达式找到并替换函数定义中的函数名
            import re
            # 匹配 def function_name( 的模式
            pattern = r'def\s+(\w+)\s*\('
            match = re.search(pattern, factor_func_content)

            if match:
                old_func_name = match.group(1)
                # 替换函数名为新的factor_name
                factor_func_content = re.sub(
                    rf'def\s+{re.escape(old_func_name)}\s*\(',
                    f'def {factor_name}(',
                    factor_func_content
                )

            # 保存因子文件
            factor_file_path = f"{self.factor_dir}/{factor_name}.py"
            with open(factor_file_path, 'w', encoding='utf-8') as f:
                f.write(factor_func_content)

            # 动态导入并计算因子
            module_path = f"alpha_101.{factor_name}"
            module = importlib.import_module(module_path)

            # 使用新的函数名获取函数
            if hasattr(module, factor_name):
                func = getattr(module, factor_name)
                df = self.factor_analyzer.calculate_factor(func)
                factor_col = f"F#{factor_name}#DEFAULT"
                self.factor_library_df[factor_col] = df[factor_col]
            return factor_name
        except Exception as e:
            return e

    def initialize_rag(self):
        """初始化RAG系统,将PDF文档转换为chunks并计算embeddings"""

        # 存储所有文档chunks
        all_chunks = []

        # 遍历RAG文件夹下的所有文档目录
        for doc_dir in os.listdir(self.rag_dir):
            doc_path = os.path.join(self.rag_dir, doc_dir)

            # 检查是否为目录
            if not os.path.isdir(doc_path):
                continue

            # 读取markdown文件内容
            md_files = [f for f in os.listdir(os.path.join(doc_path, 'auto'))
                        if f.endswith('.md')]

            for md_file in md_files:
                md_path = os.path.join(doc_path, 'auto', md_file)

                # 读取markdown内容
                with open(md_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # 将内容分割成chunks
                chunks = self._split_into_chunks(content)
                all_chunks.extend(chunks)

        # 计算所有chunks的embeddings
        self.chunks_text = all_chunks
        self.chunks_embeddings = self.model.encode(all_chunks)

    def _split_into_chunks(self, text: str, chunk_size: int = 1000) -> List[str]:
        """将文本分割成指定大小的chunks"""

        # 按句号分割文本
        sentences = text.split('。')

        chunks = []
        current_chunk = []
        current_size = 0

        for sentence in sentences:
            # 跳过空句子
            if not sentence.strip():
                continue

            sentence = sentence.strip() + '。'
            sentence_size = len(sentence)

            if current_size + sentence_size > chunk_size:
                # 当前chunk已满,保存并创建新chunk
                if current_chunk:
                    chunks.append(''.join(current_chunk))
                current_chunk = [sentence]
                current_size = sentence_size
            else:
                # 将句子添加到当前chunk
                current_chunk.append(sentence)
                current_size += sentence_size

        # 保存最后一个chunk
        if current_chunk:
            chunks.append(''.join(current_chunk))

        return chunks

    def get_similar_chunks(self, query: str, n: int = 5) -> List[str]:
        """获取与查询最相似的n个chunks"""
        query_embedding = self.model.encode([query])
        similarities = cosine_similarity(query_embedding, self.chunks_embeddings)
        top_indices = similarities[0].argsort()[-n:][::-1]
        return [self.chunks_text[i] for i in top_indices]

    def select_random_factors(self, n: int = 4) -> List[str]:
        """从因子库中随机选择n个因子"""
        factors = [f for f in os.listdir(self.factor_dir) if f.startswith('factor_')]
        return random.sample(factors, n)

    def load_operators_description(self) -> str:
        """加载operators的描述信息"""
        try:
            operators_df = pd.read_csv("operators_description_101.csv")
            csv_content = ""
            for _, row in operators_df.iterrows():
                csv_content += f"Expression: {row['expression']}\n"
                csv_content += f"Description: {row['description']}\n\n"
            return csv_content
        except Exception as e:
            logging.error(f"Failed to load operators description: {e}")
            return ""

    def get_factor_content(self, factor_path: str) -> Dict:
        """获取因子文件的内容,从docstring中提取数学表达式和描述"""
        try:
            # 修复：明确指定 UTF-8 编码
            with open(os.path.join(self.factor_dir, factor_path), 'r', encoding='utf-8') as f:
                content = f.read()

            # 使用AST解析Python代码获取docstring
            import ast

            tree = ast.parse(content)
            function_def = None
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    function_def = node
                    break

            if function_def and function_def.body:
                docstring = ast.get_docstring(function_def)

                # 解析docstring
                expr = ""
                desc = ""

                if docstring:
                    lines = docstring.split('\n')
                    for i, line in enumerate(lines):
                        line = line.strip()
                        if line.startswith('数学表达式:'):
                            expr = line.replace('数学表达式:', '').strip()
                        elif line.startswith('中文描述:'):
                            # 合并多行描述
                            desc_lines = []
                            j = i
                            while j < len(lines) and not lines[j].strip().startswith('因子应用场景'):
                                if j == i:
                                    desc_lines.append(lines[j].replace('中文描述:', '').strip())
                                else:
                                    desc_lines.append(lines[j].strip())
                                j += 1
                            desc = ' '.join(desc_lines).strip()

                return {
                    'code': content,
                    'expr': expr,
                    'desc': desc
                }
            else:
                logging.error(f"No function definition found in {factor_path}")
                return {'code': content, 'expr': '', 'desc': ''}

        except Exception as e:
            logging.error(f"Failed to read factor file {factor_path}: {e}")
            return {'code': '', 'expr': '', 'desc': ''}

    def parse_ai_response(self,response):
        """解析 AI 响应并提取 JSON"""
        try:
            # 获取原始内容
            raw_content = response.choices[0].message.content
            print(f"原始响应内容: {repr(raw_content)}")  # 调试用

            # 直接尝试解析 JSON
            return json.loads(raw_content)

        except json.JSONDecodeError as e:
            print(f"JSON 解析失败: {e}")
            print(f"响应内容: {raw_content}")

            # 尝试从 Markdown 代码块中提取 JSON
            return self.extract_json_from_markdown(raw_content)



    def extract_json_from_markdown(self,content):
        """从 Markdown 格式中提取 JSON"""
        if not content or content.strip() == "":
            print("响应内容为空")
            return None

        # 方法1: 尝试提取 ```json ... ``` 代码块
        json_pattern = r'```json\s*(.*?)\s*```'
        matches = re.findall(json_pattern, content, re.DOTALL)

        if matches:
            try:
                return json.loads(matches[0])
            except json.JSONDecodeError:
                pass

        # 方法2: 尝试提取 ``` ... ``` 代码块
        code_pattern = r'```\s*(.*?)\s*```'
        matches = re.findall(code_pattern, content, re.DOTALL)

        if matches:
            for match in matches:
                try:
                    return json.loads(match)
                except json.JSONDecodeError:
                    continue

        # 方法3: 查找看起来像 JSON 的部分
        # 寻找以 { 开始，以 } 结束的内容
        json_like_pattern = r'\{.*\}'
        matches = re.findall(json_like_pattern, content, re.DOTALL)

        if matches:
            for match in matches:
                try:
                    return json.loads(match)
                except json.JSONDecodeError:
                    continue

        print("无法从响应中提取有效的 JSON")
        return None

    def parse_ai_response_robust(self,response):
        """健壮的 AI 响应解析函数"""
        try:
            raw_content = response.choices[0].message.content

            # 检查是否为空
            if not raw_content or raw_content.strip() == "":
                logging.error("AI 响应内容为空")
                return None

            # 清理内容
            content = raw_content.strip()

            # 方法1: 直接解析 JSON
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                pass

            # 方法2: 从 Markdown 中提取
            extracted_json = self.extract_json_from_markdown(content)
            if extracted_json:
                return extracted_json

            # 方法3: 尝试修复常见的 JSON 问题
            # 移除可能的前缀/后缀
            if content.startswith('```json'):
                content = content[7:]
            if content.endswith('```'):
                content = content[:-3]

            content = content.strip()

            try:
                return json.loads(content)
            except json.JSONDecodeError as e:
                logging.error(f"JSON 解析最终失败: {e}")
                logging.error(f"内容: {repr(content)}")
                return None

        except Exception as e:
            logging.error(f"解析 AI 响应时出错: {e}")
            return None
    def construct_prompt(self,
                         reference_factors: List[str],
                         context:str,
                         history_output: str = "",
                         user_feedback: str = "") -> str:
        """构建prompt"""

        # 1. 获取operators描述
        csv_content = self.load_operators_description()

        # 2. 构建参考因子内容
        reference_content = ""
        for factor in reference_factors:
            factor_content = self.get_factor_content(factor)
            reference_content += f"\n参考因子 {factor}:\n"
            reference_content += f"数学表达式: {factor_content['expr']}\n"
            reference_content += f"描述: {factor_content['desc']}\n"
            reference_content += f"代码实现:\n{factor_content['code']}\n"

        # 3. 构建完整prompt
        prompt = f"""
        作为一个量化交易因子专家，请参考以下随机选择的{len(reference_factors)}个因子实现，生成一个新的创新性因子。

            参考内容:
            {reference_content}
            
            相关研究资料:
            {context}
            
            新的factor交易因子必须具有足够的创新，并且严格遵循以下要求：
            
            1. 生成的factor因子必须参考提供的参考交易factor，在此基础上适当使用提供的参考因子的元素。
            
            2. 生成的factor相较于提供的参考因子必须要具有创新性的地方，可以体现在因子的结构创新、因子计算的逻辑创新、因子计算的元素组成创新等方面。
            
            3. 生成的factor信号函数仅以一个dataframe和**kwargs作为唯二输入，dataframe会包含交易信息，**kwargs会包含关键字参数信息，不接受任何其他类型的输入。
            
            4. 生成的factor因子的'factor_func'格式需要与参考交易因子的'factor_func'格式相同，包含library导入，注释部分还要包含数学公式和参数解释。
            
            5. 除此之外不会帮助import任何library，生成的factor因子必须要考虑是否需要import需要的library，例如numpy库，来保证factor的正常运行。
            
            6. factor_col = f"F#{{factor_name}}#{{tag}}"",最后返回值为："data[factor_col] = factor\nreturn data"
            
            7. 如果用户给出了历史输出，需要根据历史输出对factor进行针对性的提升:
            {history_output}
            
            8. 如果用户提出了后续的改进方向，需要根据改进建议对factor进行针对性的提升:
            {user_feedback}
            
            9. 输出的时候需要加三行:
            tag = kwargs.get("tag", "DEFAULT")
            factor_name = inspect.currentframe().f_code.co_name
            factor_col = f"F#{{factor_name}}#{{tag}}"
            最后返回值为："data[factor_col] = factor\nreturn data"
            
            11. factor的function必须要导入inspect库和operators:
            'import inspect'
            'from operators import *'
            
            12. 生成的factor因子必须要考虑是否需要import需要的library，例如numpy库，来保证factor的正常运行。
            
            注意：
            新因子中的计算方法尽量调用以下csv中定义的算子，其中expression是该算子的函数名(调用方式)，description是该算子的描述，尽量不要在因子函数内部自行计算：
            
            {csv_content}
            
            输入数据：
            根据不同市场，输入的dataframe包含以下字段：
            
            股票市场数据字段：
            - 'dt': 交易日期
            - 'symbol': 股票代码
            - 'open': 开盘价
            - 'high': 最高价
            - 'low': 最低价
            - 'close': 收盘价
            - 'pre_close': 前一日收盘价
            - 'returns': 当前收盘价与前一日收盘价的收益列
            - 'vol': 成交量
            - 'amount': 成交额
            - 'vwap': 成交量加权平均价
            - 'turnover_ratio': 换手率
            - 'free_share': 流通股数
            - 'total_share': 总股数
            - 'free_mv': 流通市值
            - 'total_mv': 总市值
            
            对于factor中出现的其他参数，需要你对data处理后得到这些参数进行计算。
            
            请输出一个JSON格式的对象，包含以下字段：
            1. factor：描述factor的英文名称（简洁、清晰）
            2. expr：factor的数学表达式
            3. desc：定义factor的具体描述，需要有对factor的大致功能、应用场景和参数介绍
            4. factor_func：定义factor的具体实现代码，函数名和描述factor的英文名称保持一致
            
            输出格式示例：
            ```json
        {{
            "factor": "factor_name",
            "expr": "mathematical_expression",
            "desc": "factor_description",
            "factor_func": "string funtion code"
        }}
        ```
            
            """
        return prompt

    def generate_factor(self,
                        reference_factors: List[str],
                        context:str,
                        history_output: str = "",
                        user_feedback: str = "") -> Dict:
        """使用大模型生成新因子"""
        # 构建prompt
        prompt = self.construct_prompt(reference_factors, context,history_output, user_feedback)

        # 调用API生成因子
        response = self.openai_client.chat.completions.create(
            model="google/gemini-2.5-flash-preview-05-20",
            messages=[{"role": "user", "content": prompt}]
        )

        # 解析响应
        result = self.parse_ai_response_robust(response)

        return result



    def economic_reasoning(self, factor: Dict,stats):
        """经济学意义检验"""
        # 构建经济学意义检验的prompt
        prompt = f"""请评估以下因子是否可以入库：
        因子描述：{factor['desc']}
        因子表达式：{factor['expr']}
        因子表现：{stats}

        在我们的设定中ic均值绝对值大于0.01相关性绝对值低于0.7就是优秀的因子，对于优秀的因子请谨慎评价，不要轻易舍弃优秀的因子，从以下几个方面进行评估该因子的表现是否合理,不需要特别严格：
        1. 因子是否反映了某种明确的交易行为或市场现象
        2. 因子的计算逻辑是否具有经济学解释
        

        

        请给出详细的分析和最终的判断（True/False）
        
        请输出一个JSON格式的对象，包含以下字段：
            1. analysis：关于这个因子的详细分析
            2. decision：基于分析给出判断，只用True或者False来表示，True代表正向评价，False代表负向评价。
        
        输出格式示例：
            ```json
        {{
            "analysis": "analysis",
            "decision": "decision",

        }}
        ```
        """

        response = self.openai_client.chat.completions.create(
            model="google/gemini-2.5-flash-preview-05-20",
            messages=[{"role": "user", "content": prompt}]
        )
        print(response.choices[0].message.content)
        # 解析响应判断是否通过

        return ("True" in response.choices[0].message.content or "true" in response.choices[0].message.content), response.choices[0].message.content

    def update_context(self, old_context, feedback:str ,analysis,new_factor: Dict, stats: Dict):
        """
        更新上下文信息，加入生成结果的反馈

        Args:
            old_context: 原有的上下文信息
            new_factor: 新生成的因子信息
            stats: 因子评估统计信息，包含ic和相关性统计

        Returns:
            更新后的上下文信息
        """
        # 构建失败原因分析
        failure_analysis = []

        # 分析IC
        ic_stats = stats['ic']
        if abs(ic_stats['ic_mean']) <= self.config['ic_threshold']:
            failure_analysis.append(
                f"因子IC不足: IC均值为{ic_stats['ic_mean']:.4f}, "
                f"小于阈值{self.config['ic_threshold']}"
            )

        # 分析相关性
        corr_stats = stats['correlation']
        if corr_stats['max_abs_corr'] >= self.config['correlation_threshold']:
            failure_analysis.append(
                f"因子相关性过高: 与因子{corr_stats['max_corr_factor']}的相关性为"
                f"{corr_stats['max_abs_corr']:.4f}, 大于阈值{self.config['correlation_threshold']}"
            )

        # 构建反馈信息
        feedback += f"""
    基于上一次生成的因子反馈:

    1. 因子表达式: {new_factor['expr']}
    2. 因子描述: {new_factor['desc']}

    评估结果:
    - IC均值: {ic_stats['ic_mean']:.4f}
    - IC波动率: {ic_stats.get('ic_std', 0):.4f}
    - IC_IR: {ic_stats.get('ic_ir', 0):.4f}
    - 最大相关性: {corr_stats['max_abs_corr']:.4f} (与因子: {corr_stats['max_corr_factor']})

    需要改进的方面:
    {chr(10).join(f"- {item}" for item in failure_analysis)}
    评价:
    {analysis}

    """


        # 获取新的相关文档片段
        new_chunks = self.get_similar_chunks(
            f"{new_factor['desc']}",
            n=2
        )

        # 合并上下文信息
        combined_set = set(new_chunks)
        combined_set.update(old_context)
        updated_context = list(combined_set)


        return updated_context, feedback

    def mine_factor(self):
        """主循环：挖掘新因子"""
        global os
        i=0
        n=0
        py_file = [f for f in os.listdir(self.factor_dir) if f.startswith('factor')]

        max_file = max(py_file)

        number = int(re.search(r'\d+', max_file).group()) if re.search(r'\d+', max_file) else None
        print(number)
        while i < 100:
            # 1. 随机选择参考因子
            print(f'第{i+1}组因子')
            reference_factors = self.select_random_factors()

            # 2. 获取相关chunks
            reference_desc=""
            for factor in reference_factors:
                factor_content = self.get_factor_content(factor)

                reference_desc += f"\n参考因子 {factor}:\n"
                reference_desc += f"描述: {factor_content['desc']}\n"

            context = self.get_similar_chunks(str(reference_desc))
            feedback=""
            for attempt in range(5):  # 每组参考因子最多尝试5次
                # 3. 生成新因子
                try:
                    print(f'第{i + 1}组因子的第{attempt+1}次尝试')
                    if attempt >= 1:
                        context_big = self.get_similar_chunks(str(reference_desc), 5 * (attempt + 1))
                        context_small = self.get_similar_chunks(str(reference_desc), 5 * (attempt))
                        context_big_set = set(context_big)
                        context_small_set = set(context_small)
                        context_set = set(context)
                        context_set= context_set|(context_big_set-context_small_set)
                        context=list(context_set)
                    new_factor = self.generate_factor(reference_factors,"\n".join(context),history_output=feedback)
                    n=n+1

                    factor_name=self.save_factor(new_factor,number+n)

                    if factor_name ==f"factor_{number+n:04d}":
                        # 4. 评估因子
                        passed, stats = self.evaluate_factor(factor_name)
                        print(stats)
                        analysis = None
                        if passed:

                            eco,analysis=self.economic_reasoning(new_factor,stats)
                            if eco:
                                print('通过经济学验证')
                                break
                            else:
                                print('未通过经济学检验')

                        self.factor_library_df.drop(f"F#{factor_name}#DEFAULT", axis=1, inplace=True)
                        import os

                        factor_file_path = f"{self.factor_dir}/{factor_name}.py"

                        if os.path.exists(factor_file_path):
                            os.remove(factor_file_path)
                        # 更新context，加入失败原因和相似chunks
                        context,feedback = self.update_context(context, feedback, analysis, new_factor, stats)
                    else:
                        name=f'factor_{number+n:04d}'
                        import os
                        factor_file_path = f"{self.factor_dir}/{name}.py"
                        if os.path.exists(factor_file_path):
                            os.remove(factor_file_path)
                        analysis=str(factor_name)
                        stats={'ic': {'ic_mean':0}, 'correlation': {'max_abs_corr':0,'max_corr_factor':0}}
                        context, feedback = self.update_context(context, feedback, analysis, new_factor, stats)
                except Exception as e:
                    feedback = str(e)
                    continue

            i = i + 1

        return 'no factor found'

if __name__ == "__main__":
    config={'ic_threshold':0.01,
            'correlation_threshold':0.7}
    f = FactorMiningSystem(config=config,openrouter_api_key='')
    print(f.factor_library_df)
    factor=f.mine_factor()
    print(factor)


