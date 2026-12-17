import numpy as np
import matplotlib.pyplot as plt

# fitness
def fitness(x, y):
    return np.sin(np.pi * x)**2 + (x - 1)**2 * (1 + np.sin(np.pi * y)**2) + (y - 1)**2

# inicializa uma população aleatória
def inicializar_populacao(tamanho, limites):
    return np.random.uniform(limites[0], limites[1], (tamanho, 2))

# seleção por ranking
def selecao_por_ranking(populacao, valores_fitness):
    indices_ordenados = np.argsort(-valores_fitness) 
    populacao_ordenada = populacao[indices_ordenados]
    n = len(populacao)
    probabilidades = np.array([1 / (i + 1) for i in range(1, n + 1)])
    probabilidades /= probabilidades.sum() 
    indices_selecionados = np.random.choice(n, size=n, p=probabilidades)
    return populacao_ordenada[indices_selecionados]

# cruzamento aritmético
def cruzamento_aritmetico(pai1, pai2, taxa_cruzamento, limites):
    if np.random.rand() < taxa_cruzamento: 
        beta = np.random.uniform(0, 1)  # bt aleatório
        filho1 = beta * pai1 + (1 - beta) * pai2
        filho2 = beta * pai2 + (1 - beta) * pai1
        filho1 = np.clip(filho1, limites[0], limites[1])
        filho2 = np.clip(filho2, limites[0], limites[1])
        return filho1, filho2
    return pai1, pai2  

# mutação gaussiana
def mutacao_gaussiana(individuo, taxa_mutacao, limites, variancia):
    if np.random.rand() < taxa_mutacao:  
        desvio_padrao = np.sqrt(variancia)
        mutacao = np.random.normal(individuo, desvio_padrao, size=individuo.shape)
        individuo = mutacao
        individuo = np.clip(individuo, limites[0], limites[1])
    return individuo

# algoritmo genético
def algoritmo_genetico(geracoes, tamanho_populacao, taxa_mutacao, taxa_cruzamento, limites):
    # inicializa a pop.
    populacao = inicializar_populacao(tamanho_populacao, limites)
    melhor_fitness = []  # lista para armazenar o melhor fitness por geração
    fitness_medio = []  # armazenar o fitness médio por geração

    # variável para armazenar o melhor fitness global
    melhor_fitness_global = 0

    for geracao in range(geracoes):
        # calcula o fitness de cada indivíduo
        valores_fitness = np.array([fitness(ind[0], ind[1]) for ind in populacao])
        melhor_fitness_da_geracao = np.max(valores_fitness)  # obtem o melhor fitness

        # atualiza o melhor fitness global se for melhor que o anterior
        melhor_fitness_global = max(melhor_fitness_global, melhor_fitness_da_geracao)
        melhor_fitness.append(melhor_fitness_global)

        fitness_medio.append(np.mean(valores_fitness))  # armazena o fitness médio da geração

        # geração do gráfico do comportamento dapopulação
        x = np.linspace(limites[0], limites[1], 100)
        y = np.linspace(limites[0], limites[1], 100)
        X, Y = np.meshgrid(x, y)
        Z = fitness(X, Y)

        plt.figure()
        plt.contourf(X, Y, Z, levels=20, cmap='RdYlBu_r')
        plt.colorbar(label="Fitness")
        plt.scatter(populacao[:, 0], populacao[:, 1], c='black', marker='o', s=10)
        plt.title(f"População na geração {geracao}")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.grid()
        plt.savefig(f"grafico_populacao_geracao_{geracao}.png")
        plt.close()

        # seleção por ranking
        populacao_selecionada = selecao_por_ranking(populacao, valores_fitness)

        # cruzamento
        nova_populacao = []
        for i in range(0, len(populacao_selecionada), 2):
            if i + 1 < len(populacao_selecionada):
                pai1, pai2 = populacao_selecionada[i], populacao_selecionada[i + 1]
                filho1, filho2 = cruzamento_aritmetico(pai1, pai2, taxa_cruzamento, limites)
                nova_populacao.extend([filho1, filho2])

        # mutação
        nova_populacao = [
            mutacao_gaussiana(individuo, taxa_mutacao, limites, variancia=0.01) for individuo in nova_populacao
        ]


        # etilismo
        melhor_individuo = populacao[np.argmax(valores_fitness)]  # encontra o melhor indivíduo
        nova_populacao[np.random.randint(len(nova_populacao))] = melhor_individuo

        # atualiza a população
        populacao = np.array(nova_populacao)

    # gráfico de fitness médio e melhor fitness
    plt.figure()
    plt.plot(melhor_fitness, label="Melhor Fitness")
    plt.plot(fitness_medio, label="Fitness Médio")
    plt.title("Comportamento do Fitness ao Longo das Gerações")
    plt.xlabel("Geração")
    plt.ylabel("Fitness")
    plt.legend()
    plt.grid()
    plt.savefig("grafico_fitness_final.png")
    plt.show()

    return melhor_fitness, fitness_medio

# dados do algoritmo
limites = [0, 4]  # intervalo de X e Y
geracoes = int(input("Escolha o número de gerações: "))
tamanho_populacao = int(input("Escolha o tamanho da população: "))
taxa_mutacao = float(input("Escolha a taxa de mutação (0 a 1): "))
taxa_cruzamento = float(input("Escolha a taxa de cruzamento (0 a 1): "))

# execução do algoritmo genético
algoritmo_genetico(geracoes, tamanho_populacao, taxa_mutacao, taxa_cruzamento, limites)
