# Metrivision-CDI1:25M

Autor: Felipe057a (GitHub)

O Metrivision-CDI1 é um modelo multimodal de visão de aproximadamente 26 milhões de parâmetros. Ele foi montado para juntar, num modelo só e pequeno o bastante para rodar localmente, quatro tarefas: detectar objetos, descrever a imagem, responder em JSON estruturado e localizar um objeto a partir de um pedido em texto.

Ele é um projeto experimental. O resultado atual já mostra o pipeline funcionando de ponta a ponta, mas os números abaixo deixam claro que ele ainda está longe de um detector de produção: acerta parte do que aponta, perde muitos objetos e falha bastante no JSON. Quem for testar deve esperar isso, e não uma ferramenta pronta.

## O que ele tenta fazer

- Detecção de objetos com caixas delimitadoras em pixels da imagem
- Descrição curta da imagem a partir dos recursos visuais
- Saída em JSON com objetos, contagens e coordenadas
- Grounding: localizar o objeto descrito em texto
- Edição preparada para Ollama, para execução local

## Arquitetura

A configuração completa combina um backbone CNN residual, uma rede piramidal de recursos (FPN), cabeças de detecção no estilo FCOS, um codificador de texto Transformer, atenção cruzada entre imagem e texto, uma cabeça de grounding e um decodificador de legenda com atenção.

- Parâmetros treináveis: 25.972.694
- Entrada de imagem: 384 x 384
- Classes de detecção: 80 classes do COCO

O treino usou um subconjunto curado do COCO 2017, com pelo menos 62.000 imagens únicas, anotações de objetos e legendas.

## Resultado do treino de 12 épocas

| Métrica | Resultado |
| --- | ---: |
| Épocas | 12 |
| Loss de treino | 4,2047 |
| Loss de validação | 4,3455 |
| mAP50 | 12,17% |
| Precisão | 67,07% |
| Recall | 24,96% |

Em palavras simples: a precisão é bem maior que o recall. Quando o modelo decide apontar um objeto, ele acerta uma parte razoável das vezes para um modelo desse tamanho, mas deixa passar a maioria dos objetos. É por isso que o mAP50 fica em 12,17%.

## Bateria de testes com 50 casos

| Teste | Resultado |
| --- | ---: |
| Detecção de algum objeto | 41/50 |
| Objeto alvo correto | 20/50 |
| Grounding guiado por texto | 15/25 |
| IoU médio no grounding | 0,5614 |
| JSON gerado | 6/50 |

A diferença entre 41/50 e 20/50 é o ponto central: encontrar alguma coisa na imagem é uma coisa, acertar o objeto alvo é outra. E o JSON, com 6/50, ainda não é uma saída em que dê para confiar sem validação.

## Ollama

A edição para Ollama vem de um checkpoint de apenas 3 épocas, então é mais fraca que o checkpoint de 12 épocas das métricas acima. Ela existe para testar o empacotamento e a execução local, não para representar o melhor resultado do projeto.

Para rodar, são necessários dois arquivos juntos, na mesma pasta do Modelfile:

- o GGUF do modelo;
- o arquivo mmproj correspondente, que faz a ligação da imagem com o modelo. Sem ele, a parte visual não funciona como esperado.

Com os dois arquivos no lugar, o modelo local pode ser criado a partir do Modelfile deste repositório:

```bash
ollama create felipe057a/metrivision-cdi1:25m -f Modelfile
ollama run felipe057a/metrivision-cdi1:25m
```

Use o Modelfile como está, sem acrescentar prompt de sistema. Nos testes, esse modelo não se deu bem com esse tipo de instrução, então o Modelfile não traz nenhuma.

## Pesos e arquivos grandes

Os pesos finais e os arquivos grandes ainda não estão anexados neste repositório. Eles estão guardados fora daqui, em armazenamento privado, e este README não traz link público para eles porque ainda não há um link público verificado para publicar.

O lugar previsto para esses arquivos é a aba de releases deste repositório. A release inicial foi criada justamente para receber, como anexos, os pesos e os arquivos da edição Ollama (GGUF e mmproj). Enquanto os anexos não estiverem lá, considere público apenas o código, esta documentação, o MODEL_CARD e o Modelfile.

## Limitações

- Recall de 24,96%: muitos objetos reais ficam de fora.
- mAP50 de 12,17%: caixas imprecisas e classes confundidas são comuns.
- Objeto alvo correto em 20/50 casos da bateria.
- Grounding em 15/25, com IoU médio de 0,5614.
- JSON gerado em apenas 6/50 casos; valide sempre a saída.
- Descrições podem inventar detalhes que não estão na imagem.
- Só reconhece as 80 classes do COCO; o resto tende a ser forçado para a classe mais parecida.
- Objetos pequenos, sobrepostos ou em cenas cheias pioram o resultado.
- A edição Ollama, de 3 épocas, é mais fraca que o checkpoint de 12 épocas.

## Uso pretendido

Estudo, experimentação local e teste de pipeline de visão multimodal. Não use para vigilância, segurança, medicina, direção, contagem oficial ou qualquer decisão em que um objeto perdido tenha consequência séria.

## Estrutura do repositório

- `README.md`: esta página
- `MODEL_CARD.md`: ficha do modelo, com métricas e limitações
- `Modelfile`: preparação da edição Ollama
- `detector_multimodal_25m_colab.ipynb`: notebook do modelo
- `train_colab.py`: treino
- `inference_loader.py`: carregamento para inferência
- `requirements.txt`: dependências

## Licença

MIT. Os dados seguem as condições de uso do COCO.
