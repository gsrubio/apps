# Segundo cérebro

Biblioteca de destaques e notas de livros e artigos. Roda como artefato no claude.ai.

- `index.html`: a página inteira (sem build). Depois de alterar, republique o artefato.
- Dados: ficam no banco do artefato, nunca neste repositório (ele é público).
- Capacidades declaradas no artefato:

```json
{
  "db": {"rules": [{"path": "", "read": "owner", "write": "owner"}]},
  "mcp": {"servers": [
    {"server": "Readwise", "tools": ["readwise_list_highlights", "reader_list_documents"]},
    {"server": "Google Drive", "tools": ["create_file"]}
  ]},
  "downloads": true
}
```

## Backup

Aba Backup: baixar JSON (restaurável) ou Markdown, ou salvar o JSON no Google Drive.
