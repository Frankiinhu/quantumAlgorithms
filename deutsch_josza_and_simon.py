"""
Implementação dos Algoritmos Quânticos de Deutsch-Jozsa e Simon em Python
utilizando estritamente Matrizes Complexas e Álgebra Linear Operacional.

Regras seguidas:
1. Cada operador é uma matriz complexa em C^(2^N x 2^N).
2. Composição sequencial (horizontal) é o Produto de Matrizes (@).
3. Composição paralela (vertical) é o Produto Tensorial (np.kron).
"""

import numpy as np

# ==============================================================================
# OPERADORES FUNDAMENTAIS E FUNÇÃO DE PRODUTO TENSORIAL PARALELO
# ==============================================================================

# Matriz Identidade I (2x2)
I = np.eye(2, dtype=complex)

# Porta de Hadamard H (2x2)
H = (1.0 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)

# Porta Pauli-X / NOT (2x2)
X = np.array([[0, 1], [1, 0]], dtype=complex)


def produto_tensorial_paralelo(lista_matrizes):
    """
    Realiza a composição paralela (vertical) de operadores usando o Produto de Kronecker.
    
    Exemplo para 3 operadores: A (X) B (X) C
    """
    res = lista_matrizes[0]
    for m in lista_matrizes[1:]:
        res = np.kron(res, m)
    return res


# ==============================================================================
# 1. ALGORITMO DE DEUTSCH-JOZSA COM MATRIZES COMPLEXAS
# ==============================================================================

def deutsch_jozsa_matriz(n, f_oracle):
    """
    Implementa o Algoritmo de Deutsch-Jozsa em matrizes complexas.
    
    Dimensão total: 2^(n+1) x 2^(n+1) (n qubits de entrada + 1 qubit ancilla).
    
    Parâmetros:
        n (int): Número de qubits do registrador de entrada.
        f_oracle (função): Função booleana f: {0,1}^n -> {0,1}.
        
    Retorna:
        probs (np.ndarray): Probabilidades do registrador de entrada.
        is_constant (bool): True se a função for constante, False se balanceada.
    """
    dim_in = 2**n
    dim_total = 2**(n + 1)
    
    # --- Passo 1: Construção da Matriz do Oráculo U_f ---
    # U_f |x>|y> = |x>|y XOR f(x)>
    U_f = np.zeros((dim_total, dim_total), dtype=complex)
    for x in range(dim_in):
        fx = f_oracle(x)
        for y in range(2):
            idx_in = (x << 1) | y
            idx_out = (x << 1) | (y ^ fx)
            U_f[idx_out, idx_in] = 1.0
            
    # --- Passo 2: Composição Paralela (Produto Tensorial) ---
    # Camada 1: H^(x n) (X) H  (Aplica Hadamard em todos os n+1 qubits)
    H_camada1 = produto_tensorial_paralelo([H] * (n + 1))
    
    # Camada 2: H^(x n) (X) I  (Aplica Hadamard nos n qubits e Identidade na ancilla)
    H_camada2 = produto_tensorial_paralelo([H] * n + [I])
    
    # --- Passo 3: Composição Sequencial (Produto de Matrizes) ---
    # U_total = H_camada2 @ U_f @ H_camada1
    U_total = H_camada2 @ U_f @ H_camada1
    
    # --- Passo 4: Estado Inicial |psi_0> = |0>^n |1> ---
    ket_0_n = np.zeros(dim_in, dtype=complex)
    ket_0_n[0] = 1.0
    ket_1 = np.array([0.0, 1.0], dtype=complex)
    
    psi_0 = np.kron(ket_0_n, ket_1)
    
    # --- Passo 5: Aplicação Sequencial ao Estado ---
    psi_final = U_total @ psi_0
    
    # --- Passo 6: Medição do Registrador de Entrada ---
    probs_in = np.zeros(dim_in)
    for x in range(dim_in):
        idx_y0 = (x << 1) | 0
        idx_y1 = (x << 1) | 1
        probs_in[x] = np.abs(psi_final[idx_y0])**2 + np.abs(psi_final[idx_y1])**2
        
    prob_0n = probs_in[0]
    is_constant = np.isclose(prob_0n, 1.0)
    
    return probs_in, is_constant


# ==============================================================================
# 2. ALGORITMO DE SIMON COM MATRIZES COMPLEXAS
# ==============================================================================

def simon_matriz(n, f_oracle):
    """
    Implementa o Algoritmo de Simon em matrizes complexas.
    
    Dimensão total: 2^(2n) x 2^(2n) (n qubits de entrada + n qubits de saída).
    
    Parâmetros:
        n (int): Número de qubits por registrador.
        f_oracle (função): Função 2-para-1 ou 1-para-1 com período s (string s).
        
    Retorna:
        probs (np.ndarray): Vetor de probabilidades para cada string z no 1º registrador.
    """
    dim_reg = 2**n
    dim_total = 2**(2 * n)
    
    # --- Passo 1: Construção da Matriz do Oráculo U_f ---
    # U_f |x>|y> = |x>|y XOR f(x)>
    U_f = np.zeros((dim_total, dim_total), dtype=complex)
    for x in range(dim_reg):
        fx = f_oracle(x)
        for y in range(dim_reg):
            idx_in = (x << n) | y
            idx_out = (x << n) | (y ^ fx)
            U_f[idx_out, idx_in] = 1.0
            
    # --- Passo 2: Composição Paralela (Produto Tensorial) ---
    # H_camada = H^(x n) (X) I^(x n)
    H_n = produto_tensorial_paralelo([H] * n)
    I_n = produto_tensorial_paralelo([I] * n)
    Op_camada = np.kron(H_n, I_n)
    
    # --- Passo 3: Composição Sequencial (Produto de Matrizes) ---
    # U_total = Op_camada @ U_f @ Op_camada
    U_total = Op_camada @ U_f @ Op_camada
    
    # --- Passo 4: Estado Inicial |psi_0> = |0>^n |0>^n = |0>^(2n) ---
    psi_0 = np.zeros(dim_total, dtype=complex)
    psi_0[0] = 1.0
    
    # --- Passo 5: Evolução do Estado ---
    psi_final = U_total @ psi_0
    
    # --- Passo 6: Medição do Registrador de Entrada ---
    probs_z = np.zeros(dim_reg)
    for z in range(dim_reg):
        sum_prob = 0.0
        for y in range(dim_reg):
            idx = (z << n) | y
            sum_prob += np.abs(psi_final[idx])**2
        probs_z[z] = sum_prob
        
    return probs_z


# ==============================================================================
# EXECUÇÃO E TESTES DEMONSTRATIVOS
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print(" 1. DEMONSTRAÇÃO DO ALGORITMO DE DEUTSCH-JOZSA (n = 2)")
    print("=" * 60)
    
    # Teste 1.1: Função Constante f(x) = 1
    f_const = lambda x: 1
    probs_c, is_c = deutsch_jozsa_matriz(n=2, f_oracle=f_const)
    print(f"Função Constante f(x) = 1:")
    print(f"  P(|00>) = {probs_c[0]:.4f}")
    print(f"  Resultado: {'CONSTANTE' if is_c else 'BALANCEADA'}\n")
    
    # Teste 1.2: Função Balanceada f(x) = x % 2
    f_bal = lambda x: x % 2
    probs_b, is_b = deutsch_jozsa_matriz(n=2, f_oracle=f_bal)
    print(f"Função Balanceada f(x) = x % 2:")
    print(f"  P(|00>) = {probs_b[0]:.4f}")
    print(f"  Resultado: {'CONSTANTE' if is_c else 'BALANCEADA'}\n")
    
    print("=" * 60)
    print(" 2. DEMONSTRAÇÃO DO ALGORITMO DE SIMON (n = 2)")
    print("=" * 60)
    
    # Período secreto c = 3 ('11' em binário)
    secret_s = 3
    f_simon = lambda x: min(x, x ^ secret_s) # Função 2-para-1 com período s=3
    
    probs_s = simon_matriz(n=2, f_oracle=f_simon)
    print(f"Período Secreto Configurado s = {secret_s} ('11' em binário):")
    for z in range(4):
        s_dot_z = bin(z & secret_s).count('1') % 2
        print(f"  z = {z:02b} | Probabilidade = {probs_s[z]:.4f} | z . s (mod 2) = {s_dot_z}")
