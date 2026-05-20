#Exemplo de algoritmo simples de análise de crédito usando Perceptron
# Fórmula: Z = w¹x¹ + w²x² + wnxn + b


#Peso 1: peso para histórico de dívida
w1 = -0.4
#Peso 2: peso associado ao saldo disponível
w2 = 0.6
learning_rate = 0.1
bias = -3

# Saldo alto e dívida baixa: aprovação
# Dívida alta e saldo baixo: reprovação

def predict(x1, x2):
    soma_ponderada = x1 * w1 + x2 * w2
    result = soma_ponderada + bias

    if result >= 0:
        output = 1
    else:
        output = 0
    return output


# [dívida, saldo, aprovado (1) ou não aprovado (0)]
dataset = [
    [1, 1.5, 1],
    [3, 1, 0],
    [3, 0.3, 0],
    [1, 2, 1],
    [0.5, 2, 1],
    [0.5, 1.3, 1],
    [0.2, 0.8, 1]
]
# loop pra percorrer o treino
for epoch in range(100):

    total_error = 0
    print("\nTreino: " + str(epoch + 1))

    for data in dataset:
        x1 = data[0]
        x2 = data[1]
        expected = data[2]

        entry = predict(x1, x2)
        error = expected - entry
        total_error += abs(error)

        print("\nEsperado: ", expected)
        print("Resultado da entrada: ", entry)
        print("Erro: ", error)

        w1 = w1 + learning_rate * error * x1
        w2 = w2 + learning_rate * error * x2
        bias = bias + learning_rate * error

    if total_error == 0:
        break
    print("\nTotal de erros da época " + str(epoch + 1), ":", total_error)

# dados atualizados após o treino
print("\nNovo peso 1:", round(w1, 2))
print("Novo peso 2:", round(w2, 2))
print("Novo bias:", round(bias, 2))
