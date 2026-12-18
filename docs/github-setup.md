# GitHub 建库与推送

本仓库已经初始化为本地 Git 仓库（默认分支 `main`）。下面是推送到 GitHub 的常规方法。

## 方式一：GitHub CLI（推荐）

先安装 GitHub CLI 并登录：

```bash
gh auth login
```

确认登录状态：

```bash
gh auth status
```

在仓库根目录创建远程仓库并推送：

```bash
gh repo create multimodal-algorithm-roadmap \
  --public \
  --source=. \
  --remote=origin \
  --push
```

如果名称已被占用，换成自己的名字。也可以把 `--public` 改成 `--private`。

## 方式二：网页建库后推送

先在 GitHub 建一个空仓库（不要勾选 README、.gitignore 或 License），再执行：

```bash
git remote add origin https://github.com/<你的用户名>/multimodal-algorithm-roadmap.git
git push -u origin main
```

如果使用 SSH：

```bash
git remote add origin git@github.com:<你的用户名>/multimodal-algorithm-roadmap.git
git push -u origin main
```

## 注意事项

- 不要提交模型权重、数据集、`.env`、API Key。`.gitignore` 已覆盖常见文件。
- 大文件确有必要用 Git LFS；但课程仓库通常不需要提交模型。
- 推送前运行 `git status`，确认没有敏感信息。
- 如果要在本会话里直接调用 GitHub API，需要已挂载的 GitHub MCP 或已配置凭据；MCP 授权连接后可以直接在会话中操作。
