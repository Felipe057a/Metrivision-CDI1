# Metrivision-CDI1:25M

Autor: Felipe057a (GitHub)

O Metrivision-CDI1 é um modelo multimodal de visão de aproximadamente 26 milhões de parâmetros, feito para estudar detecção de objetos, descrição de imagem, saída estruturada em JSON e localização de objetos a partir de um pedido em texto. É um projeto experimental e pequeno: serve para pesquisa, testes locais e aprendizado sobre o pipeline completo, não como detector pronto para produção.

## Arquitetura

A configuração completa combina um backbone CNN residual, uma rede piramidal de recursos (FPN), cabeças de detecção no estilo FCOS, um codificador de texto Transformer, atenção cruzada entre imagem e texto, uma cabeça de grounding e um decodificador de legenda com atenção.

- Parâmetros treináveis: 25.972.694
- Entrada de imagem: 384 x 384
- Classes de detecção: 80 classes do COCO
- Saídas previstas: caixas delimitadoras em pixels da imagem, descrição, JSON com objetos, contagens e coordenadas, e localização guiada por texto

## Dados de treino

O treino usou um subconjunto curado do COCO 2017, com pelo menos 62.000 imagens únicas, anotações de objetos e legendas. Como o conjunto é um subconjunto e o modelo é pequeno, ele não cobre bem cenas raras, objetos muito pequenos, oclusões fortes nem vocabulário fora do domínio do COCO.

## Resultado do treino de 12 épocas

Estes são os números registrados para o checkpoint de 12 épocas. Eles devem ser lidos como resultado de um modelo experimental, não como promessa de desempenho em imagens fora da avaliação.

| Métrica | Resultado |
| --- | ---: |
| Épocas | 12 |
| Loss de treino | 4,2047 |
| Loss de validação | 4,3455 |
| mAP50 | 12,17% |
| Precisão | 67,07% |
| Recall | 24,96% |

A leitura mais honesta desses números é simples: quando o modelo aponta um objeto, ele acerta com frequência razoável para o tamanho dele, mas deixa passar muita coisa. O recall de 24,96% e o mAP50 de 12,17% mostram que ele ainda perde objetos, confunde classes parecidas e nem sempre acerta a caixa com a precisão que uma aplicação real exigiria.

## Bateria de testes com 50 casos

Além das métricas acima, foi rodada uma bateria de 50 casos. O resultado foi:

| Teste | Resultado |
| --- | ---: |
| Detecção de algum objeto | 41/50 |
| Objeto alvo correto | 20/50 |
| Grounding guiado por texto | 15/25 |
| IoU médio no grounding | 0,5614 |
| JSON gerado | 6/50 |

Na prática: ele costuma encontrar alguma coisa na imagem, mas acertar exatamente o objeto pedido é bem mais difícil. O JSON também ainda é fraco: em só 6 dos 50 casos ele gerou a saída estruturada esperada, então quem for usar precisa validar a saída e tratar falhas de formato.

## Edição para Ollama

A edição preparada para Ollama vem de um checkpoint mais curto, de 3 épocas, e é mais fraca que o checkpoint de 12 épocas descrito acima. Ela deve ser tratada como uma prova de empacotamento e de execução local, não como a melhor versão do modelo.

Para rodar essa edição, são necessários dois arquivos juntos: o GGUF do modelo e o arquivo mmproj correspondente, que é a parte que liga a imagem ao modelo. Sem o mmproj, o Ollama não recebe a informação visual do jeito esperado. Use o Modelfile do repositório como está, sem acrescentar prompt de sistema: nos testes, esse modelo não se deu bem com esse tipo de instrução.

Nome previsto no Ollama: `felipe057a/metrivision-cdi1:25m`.

## Pesos e arquivos grandes

Os pesos finais e os arquivos grandes ainda não estão anexados neste repositório. Eles estão guardados fora daqui, em armazenamento privado, e não há link público verificado para eles neste texto. Quando forem publicados, o lugar previsto é a aba de releases deste repositório, como arquivos anexados à release, junto do GGUF e do mmproj da edição Ollama.

Enquanto isso, o que está público aqui é o código, a documentação e o Modelfile de preparação. Não considere o modelo baixável a partir deste repositório até os anexos aparecerem na release.

## Limitações conhecidas

- Recall baixo: muitos objetos reais não são detectados.
- mAP50 baixo: a localização das caixas ainda é imprecisa em boa parte dos casos.
- Grounding instável: o objeto pedido em texto nem sempre é o objeto localizado.
- JSON pouco confiável: a saída estruturada falha na maioria dos casos da bateria.
- Descrições podem inventar detalhes que não estão na imagem.
- Classes fora das 80 do COCO não são reconhecidas como tais.
- Cenas com muitos objetos, objetos pequenos ou sobrepostos tendem a piorar o resultado.
- A edição Ollama, de 3 épocas, é mais fraca que o checkpoint de 12 épocas.

## Uso pretendido

Uso em estudo, experimentação local, testes de pipeline de visão multimodal e comparação de checkpoints. Não é indicado para vigilância, segurança, medicina, direção, contagem oficial ou qualquer decisão em que um objeto perdido ou uma caixa errada tenha consequência séria.

## Licença

MIT. Veja as condições de uso do COCO para os dados.
