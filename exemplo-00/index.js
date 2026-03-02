import tf from '@tensorflow/tfjs-node';

async function trainModel(inputXs, outputYs) {
    // Criamos um modelo sequencial simples
    const model = tf.sequential();
    //primeira camada da rede
    //entrada de 7 posições (idade, 3 cores e 3 localizações) e saída de 3 posições (premium, medium, basic)
   
   //80 neurônios na camada oculta
   //função de ativação ReLU para introduzir não linearidade
    model.add(tf.layers.dense({ inputShape: [7], units: 80, activation: 'relu' }));

    //camada de saída com 3 neurônios (para as 3 categorias) e função de ativação softmax para classificação
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }));

    model.compile({
        optimizer: 'adam', // Otimizador para ajustar os pesos
        loss: 'categoricalCrossentropy', // Função de perda para classificação
        metrics: ['accuracy'] // Métrica para avaliar o desempenho
    });

    // Treinamos o modelo com os dados de entrada (inputXs) e as labels (outputYs)
    await model.fit(inputXs, outputYs, {
        verbose: 0, // 0 para não mostrar os logs de progresso do treinamento
        epochs: 100, // Número de épocas para treinar
        batchSize: 3, // Tamanho do lote (todas as amostras de uma vez)
        shuffle: true, // Embaralha os dados a cada época
        callbacks: {
            // onEpochEnd: (epoch, logs) => {
            //     console.log(`Epoch ${epoch + 1}: loss = ${logs.loss}`);
            // }
        }
    });
    return model;
}

async function predict(model, novaPessoaNormalizada) {
    // Criamos um tensor a partir dos dados da nova pessoa
    const inputTensor = tf.tensor2d([novaPessoaNormalizada]);
    // Fazemos a previsão usando o modelo treinado
    const prediction = model.predict(inputTensor);
    // Obtemos os valores de probabilidade para cada categoria (vetor de 3 posições)
    const predictedValues = prediction.dataSync();
    console.log("Probabilidades previstas:", predictedValues);
    // Encontramos o índice da categoria com a maior probabilidade
    const predictedIndex = predictedValues.indexOf(Math.max(...predictedValues));
    console.log(`A nova pessoa é classificada como: ${labelsNomes[predictedIndex]}`);
}

// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

const model = await trainModel(inputXs, outputYs)

//const novaPessoa = { nome: "Maria", idade: 28, cor: "verde", localizacao: "Curitiba" }
// Normalizamos os dados da nova pessoa
// Exemplo: idade_min = 25, idade_max = 40, idade_normalizada = (28 - 25) / (40 - 25) = 0.2
const novaPessoaNormalizada = [
    0.2, // idade normalizada (28/100),
    0,   // azul
    0,   // vermelho
    1,   // verde
    0,   // São Paulo
    0,   // Rio
    1    // Curitiba
]

const previsões = await predict(model, novaPessoaNormalizada)
const resultado = labelsNomes[previsões]