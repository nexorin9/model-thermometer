# Prompt Template Module
# 实现变量替换功能，支持使用 {variable} 语法的模板化 prompt

import re
from typing import Dict, List, Optional, Any
from dataclasses import dataclass


@dataclass
class PromptTemplate:
    """Prompt 模板"""
    name: str
    content: str
    description: str
    variables: List[str]
    category: str = "general"


class PromptTemplateManager:
    """Prompt 模板管理器"""

    def __init__(self):
        """初始化模板管理器"""
        self.templates: Dict[str, PromptTemplate] = {}
        self._register_default_templates()

    def _register_default_templates(self) -> None:
        """注册默认模板"""
        default_templates = [
            PromptTemplate(
                name="coding",
                content=" bananas\n\nWrite a {language} function to {task}.\n\nRequirements:\n1. {requirement}\n2. Include error handling\n3. {extra_requirement}\n\nReturn only the code.",
                description="用于编程任务的模板",
                variables=["language", "task", "requirement", "extra_requirement"],
                category="coding"
            ),
            PromptTemplate(
                name="story",
                content="Write a {genre} story about {topic}.\n\nRequirements:\n- Length: {length}\n- Tone: {tone}\n- Include: {element}\n\nBegin the story:",
                description="用于故事创作的模板",
                variables=["genre", "topic", "length", "tone", "element"],
                category="creative"
            ),
            PromptTemplate(
                name="analysis",
                content="Analyze the following topic: {topic}\n\nPlease provide:\n1. An overview of {aspect1}\n2. A detailed examination of {aspect2}\n3. Key insights about {aspect3}\n4. {conclusion_type} conclusion\n\nAnalysis:",
                description="用于分析任务的模板",
                variables=["topic", "aspect1", "aspect2", "aspect3", "conclusion_type"],
                category="analysis"
            ),
            PromptTemplate(
                name="translation",
                content="Translate the following text from {source_lang} to {target_lang}:\n\n\"{text}\"\n\nTranslation:",
                description="用于翻译任务的模板",
                variables=["source_lang", "target_lang", "text"],
                category="translation"
            ),
            PromptTemplate(
                name="explanation",
                content="Explain {concept} to a {audience} audience.\n\nInclude:\n- A simple definition of {concept}\n- Real-world {example_type} examples\n- Why {concept} is important\n- Common {misconception_type} misconceptions\n\nExplanation:",
                description="用于解释概念的模板",
                variables=["concept", "audience", "example_type", "misconception_type"],
                category="education"
            ),
            PromptTemplate(
                name="creative_writing",
                content="Write a {style} piece about {subject}.\n\nStyle requirements:\n- Use {tone} tone\n- Include {literary_device} as a literary device\n- Target length: {length}\n\nBegin:",
                description="用于创意写作的模板",
                variables=["style", "subject", "tone", "literary_device", "length"],
                category="creative"
            ),
            PromptTemplate(
                name="question_answer",
                content="Question: {question}\n\nContext: {context}\n\nPlease answer the question based on the context. If the context is insufficient, provide your best answer anyway.\n\nAnswer:",
                description="用于问答任务的模板",
                variables=["question", "context"],
                category="general"
            ),
            PromptTemplate(
                name="summary",
                content="Summarize the following text in {num_sentences} sentences:\n\n\"{text}\"\n\nSummary:",
                description="用于摘要生成的模板",
                variables=["num_sentences", "text"],
                category="analysis"
            ),
        ]

        for template in default_templates:
            self.templates[template.name] = template

    def get_template(self, name: str) -> Optional[PromptTemplate]:
        """获取指定名称的模板

        Args:
            name: 模板名称

        Returns:
            PromptTemplate 实例，不存在则返回 None
        """
        return self.templates.get(name)

    def get_all_templates(self) -> List[PromptTemplate]:
        """获取所有模板

        Returns:
            所有模板的列表
        """
        return list(self.templates.values())

    def get_templates_by_category(self, category: str) -> List[PromptTemplate]:
        """按分类获取模板

        Args:
            category: 分类名称

        Returns:
            指定分类的模板列表
        """
        return [t for t in self.templates.values() if t.category == category]

    def register_template(self, template: PromptTemplate) -> bool:
        """注册新模板

        Args:
            template: PromptTemplate 实例

        Returns:
            True 如果注册成功
        """
        self.templates[template.name] = template
        return True

    def unregister_template(self, name: str) -> bool:
        """注销模板

        Args:
            name: 模板名称

        Returns:
            True 如果删除成功
        """
        if name in self.templates:
            del self.templates[name]
            return True
        return False

    def extract_variables(self, content: str) -> List[str]:
        """从模板内容中提取变量名

        Args:
            content: 模板内容

        Returns:
            变量名列表
        """
        pattern = r'\{([^}]+)\}'
        return re.findall(pattern, content)

    def validate_template(self, template: PromptTemplate) -> tuple[bool, List[str]]:
        """验证模板

        Args:
            template: PromptTemplate 实例

        Returns:
            (是否有效， 缺失变量列表)
        """
        variables = self.extract_variables(template.content)
        if not variables:
            return True, []
        return len(variables) > 0, variables


# 全局实例
_template_manager: Optional[PromptTemplateManager] = None


def get_template_manager() -> PromptTemplateManager:
    """获取全局模板管理器实例

    Returns:
        PromptTemplateManager 实例
    """
    global _template_manager
    if _template_manager is None:
        _template_manager = PromptTemplateManager()
    return _template_manager


def init_template_manager() -> PromptTemplateManager:
    """初始化模板管理器（用于测试）

    Returns:
        PromptTemplateManager 实例
    """
    global _template_manager
    _template_manager = PromptTemplateManager()
    return _template_manager


def render_template(template_name: str, variables: Dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """渲染模板

    Args:
        template_name: 模板名称
        variables: 变量值字典

    Returns:
        (渲染后的文本， 错误信息)
    """
    manager = get_template_manager()
    template = manager.get_template(template_name)

    if template is None:
        return None, f"Template '{template_name}' not found"

    content = template.content

    # 替换所有变量
    def replace_var(match):
        var_name = match.group(1)
        if var_name in variables:
            return str(variables[var_name])
        return match.group(0)  # 保持原样

    pattern = r'\{([^}]+)\}'
    rendered = re.sub(pattern, replace_var, content)

    return rendered, None


def list_available_templates() -> List[Dict[str, Any]]:
    """列出所有可用模板

    Returns:
        模板信息列表
    """
    manager = get_template_manager()
    return [
        {
            "name": t.name,
            "description": t.description,
            "variables": t.variables,
            "category": t.category
        }
        for t in manager.get_all_templates()
    ]
