# Server modules
"""
服务器模块 - FastAPI Web 服务和数据管理

提供以下功能：
- Web API 服务 (main.py): RESTful API 端点
- 历史记录管理 (history.py): 用户调用历史存储
- 图表数据生成 (charts.py): 可视化图表数据
- 模板化 Prompt (prompt_template.py): 变量替换和模板管理

模块结构:
    main.py              - FastAPI 应用和 API 路由
    history.py           - 历史记录 CRUD 操作
    charts.py            - 统计图表数据生成
    prompt_template.py   - Prompt 模板管理
"""

__version__ = "0.1.0"