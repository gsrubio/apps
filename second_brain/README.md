# Segundo cérebro

Biblioteca de destaques e notas de livros, guias de estudo e sínteses por autor. Roda como artefato no claude.ai.

- `index.html`: a página inteira (sem build). Depois de alterar, republique o artefato.
- Dados: ficam no banco do artefato, nunca neste repositório (ele é público).
- Capacidades declaradas no artefato:

```json
{
  "db": {"rules": [{"path": "", "read": "owner", "write": "owner"}]},
  "mcp": {"servers": [
    {"server": "Readwise", "tools": ["readwise_list_highlights", "reader_list_documents", "reader_search_documents"]},
    {"server": "Google Drive", "tools": ["create_file", "search_files"]}
  ]},
  "downloads": true
}
```

## Backup

Aba Backup: baixar JSON (restaurável) ou Markdown, ou salvar o JSON no Google Drive, na pasta “Segundo cérebro - backup” (criada se não existir). Cada backup gera um arquivo novo: o conector não permite regravar o conteúdo de um arquivo.

## Guias de estudo

Ficam na coleção `guides` do banco. O texto do guia (resumo, flashcards, quiz, glossário) é sempre escrito na língua do livro; o campo `lang` (`pt` ou `en`) define os rótulos.

## Sínteses por autor

Ficam na coleção `authors` do banco (`authors/{slug}`), escritas na língua dos artigos. Substituem a importação artigo por artigo: `themes[]` separa `summary` (dos destaques) de `context` (dos artigos completos), cada destaque aponta para o artigo (`a` → `articles[].k`), e `through` é a data usada para avisar sobre destaques mais novos. São escritas fora da página; não há botão para gerar.

Figuras: um tema pode ter `images[]` (`id` do asset do artefato, `src` original, `caption`, `a` → `articles[].k`). Exige a capability `assets`. As imagens são enviadas por fora da página; o backup JSON guarda só os ids, não os arquivos. O servidor do Medium recusa download automático, então só há figuras de outras fontes.

## Temas

Coleção `topics`: `{id, name, order, authors:[{id, role:"main"|"secondary", sections?}], guides:[bookId]}`. A Biblioteca abre agrupada por tema. Um autor secundário com `sections` (posição das seções na síntese, a partir de 1) abre só essas seções (`#s-<tema>--<autor>`). Os temas são editados por fora da página.

## Sugestões (teste)

Tema com `question` mostra o link para `#x-<tema>`. O botão procura nos documentos salvos dos autores do tema (`reader_search_documents`) e nos 500 itens mais recentes do Feed, pesquisa na web (capability `sample` com `webSearch`) e dá notas com o Claude. Nada é gravado. A chamada com busca recebe só tema, pergunta e nomes dos autores.
