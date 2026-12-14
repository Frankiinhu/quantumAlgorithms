"""
Algoritmos Quânticos de Deutsch-Jozsa, Bernstein-Vazirani e Simon em Python,
utilizando Matrizes Complexas e Álgebra Linear Operacional.

Regras seguidas:
1. Cada operador é uma matriz complexa em C^(2^N x 2^N)   (modo "matricial").
2. Composição sequencial (horizontal) é o Produto de Matrizes (@).
3. Composição paralela (vertical) é o Produto Tensorial (np.kron).

Além do modo didático "matricial", há modos eficientes que aplicam as portas
diretamente no vetor de estado (O(n 2^n) por camada de Hadamard, oráculo como
permutação) e, para Deutsch-Jozsa, o oráculo de fase sem ancilla.

Convenção de ordenação: big-endian. O qubit 0 é o mais significativo, ou seja,
|x>|y> tem índice (x * 2^n_y + y), coerente com np.kron.
"""

import numpy as np

# ==============================================================================
# OPERADORES FUNDAMENTAIS
# ==============================================================================

I = np.eye(2, dtype=complex)                                   # Identidade
H = (1.0 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)  # Hadamard
X = np.array([[0, 1], [1, 0]], dtype=complex)                  # Pauli-X / NOT


def produto_tensorial_paralelo(lista_matrizes):
    """Composição paralela (vertical): A (X) B (X) C ... via Kronecker."""
    res = lista_matrizes[0]
    for m in lista_matrizes[1:]:
        res = np.kron(res, m)
    return res


def aplica_H(psi, qubits, n_total):
    """
    Aplica Hadamard nos qubits indicados de um vetor de n_total qubits,
    sem montar a matriz 2^n x 2^n (reshape em tensor + contração qubit a qubit).
    Custo O(len(qubits) * 2^n_total).
    """
    t = psi.reshape([2] * n_total)
    for q in qubits:
        t = np.moveaxis(np.tensordot(H, t, axes=([1], [q])), 0, q)
    return t.reshape(-1)


# ==============================================================================
# UTILITÁRIOS E VALIDAÇÃO
# ==============================================================================

def produto_escalar_gf2(a, b):
    """Produto interno a . b (mod 2) entre duas strings de bits em forma de int."""
    return bin(a & b).count("1") % 2


def eh_unitaria(U, tol=1e-10):
    return np.allclose(U.conj().T @ U, np.eye(U.shape[0]), atol=tol)


def esta_normalizado(psi, tol=1e-10):
    return np.isclose(np.linalg.norm(psi), 1.0, atol=tol)


# ==============================================================================
# ORÁCULO QUÂNTICO COM CONTADOR DE CONSULTAS
# ==============================================================================

class OraculoQuantico:
    """
    U_f |x>|y> = |x>|y XOR f(x)>, com x em n_in bits e y em n_out bits.

    O oráculo é uma matriz de permutação: guardamos só o vetor de índices
    `perm` (idx_in -> idx_out). A matriz densa só é montada sob demanda
    (modo didático). O contador `consultas` conta APLICAÇÕES de U_f, que é a
    medida de complexidade do algoritmo quântico. As 2^n_in chamadas a `f`
    no construtor são custo da simulação, não consultas quânticas.
    """

    def __init__(self, f, n_in, n_out):
        self.n_in, self.n_out = n_in, n_out
        self.dim_in, self.dim_out = 2 ** n_in, 2 ** n_out
        self.tabela = np.array([f(x) for x in range(self.dim_in)], dtype=int)
        if np.any(self.tabela < 0) or np.any(self.tabela >= self.dim_out):
            raise ValueError(
                f"f deve devolver valores em [0, {self.dim_out - 1}] "
                f"({n_out} bit(s)); recebido: {self.tabela.tolist()}"
            )
        xs = np.repeat(np.arange(self.dim_in), self.dim_out)
        ys = np.tile(np.arange(self.dim_out), self.dim_in)
        self.perm = xs * self.dim_out + (ys ^ self.tabela[xs])
        self.consultas = 0
        self._matriz = None

    def matriz(self):
        """Matriz densa complexa de U_f (modo didático)."""
        if self._matriz is None:
            dim = self.dim_in * self.dim_out
            U = np.zeros((dim, dim), dtype=complex)
            U[self.perm, np.arange(dim)] = 1.0
            assert eh_unitaria(U), "U_f deveria ser unitária"
            self._matriz = U
        return self._matriz

    def aplicar(self, psi):
        """Aplica U_f ao vetor de estado como permutação de amplitudes."""
        self.consultas += 1
        saida = np.empty_like(psi)
        saida[self.perm] = psi
        return saida

    def aplicar_fase(self, psi):
        """Oráculo de fase U_f|x> = (-1)^f(x)|x> (só para f com 1 bit de saída)."""
        if self.n_out != 1:
            raise ValueError("Oráculo de fase exige f: {0,1}^n -> {0,1}.")
        self.consultas += 1
        return psi * (-1.0) ** self.tabela


# ==============================================================================
# 1. DEUTSCH-JOZSA
# ==============================================================================

def _dj_distribuicao(n, oraculo, modo):
    """
    Circuito de Deutsch-Jozsa. Devolve a distribuição de probabilidade do
    registrador de entrada (n qubits).

    modo = "matricial": U_total = (H^n (X) I) @ U_f @ H^(n+1), com ancilla.
    modo = "vetor":     mesma sequência, aplicada ao vetor, com ancilla.
    modo = "fase":      oráculo de fase (phase kickback), sem ancilla.
    """
    dim_in = 2 ** n
    ket_0_n = np.zeros(dim_in, dtype=complex)
    ket_0_n[0] = 1.0

    if modo == "matricial":
        ket_1 = X @ np.array([1.0, 0.0], dtype=complex)           # |1> = X|0>
        psi_0 = np.kron(ket_0_n, ket_1)                           # |0>^n |1>
        H_camada1 = produto_tensorial_paralelo([H] * (n + 1))     # H em todos
        H_camada2 = produto_tensorial_paralelo([H] * n + [I])     # H só na entrada
        U_total = H_camada2 @ oraculo.matriz() @ H_camada1        # sequencial
        assert eh_unitaria(U_total), "U_total deveria ser unitária"
        psi = U_total @ psi_0
        oraculo.consultas += 1   # U_total contém exatamente uma ocorrência de U_f
        probs = (np.abs(psi.reshape(dim_in, 2)) ** 2).sum(axis=1)

    elif modo == "vetor":
        ket_1 = X @ np.array([1.0, 0.0], dtype=complex)
        psi = np.kron(ket_0_n, ket_1)
        psi = aplica_H(psi, range(n + 1), n + 1)
        psi = oraculo.aplicar(psi)
        psi = aplica_H(psi, range(n), n + 1)
        probs = (np.abs(psi.reshape(dim_in, 2)) ** 2).sum(axis=1)

    elif modo == "fase":
        psi = aplica_H(ket_0_n, range(n), n)
        psi = oraculo.aplicar_fase(psi)
        psi = aplica_H(psi, range(n), n)
        probs = np.abs(psi) ** 2

    else:
        raise ValueError("modo deve ser 'matricial', 'vetor' ou 'fase'")

    assert esta_normalizado(psi), "estado deveria estar normalizado"
    return probs


def deutsch_jozsa(n, f_oracle, modo="matricial", tol=1e-9):
    """
    Algoritmo de Deutsch-Jozsa com classificação de três vias:
      P(0^n) = 1  -> constante
      P(0^n) = 0  -> balanceada
      outro valor -> promessa violada (f não é constante nem balanceada)

    Retorna um dicionário com as probabilidades, P(0^n) simulada e analítica,
    a classificação e o número de consultas quânticas e clássicas.
    """
    oraculo = OraculoQuantico(f_oracle, n, 1)
    probs = _dj_distribuicao(n, oraculo, modo)
    p0 = float(probs[0])

    # Amplitude analítica de |0^n>: (1/2^n) * soma_x (-1)^f(x)
    amp_analitica = np.sum((-1.0) ** oraculo.tabela) / 2 ** n

    if np.isclose(p0, 1.0, atol=tol):
        classificacao = "constante"
    elif np.isclose(p0, 0.0, atol=tol):
        classificacao = "balanceada"
    else:
        classificacao = "promessa violada"

    return {
        "probs": probs,
        "p0": p0,
        "p0_analitico": float(amp_analitica ** 2),
        "classificacao": classificacao,
        "consultas_quanticas": oraculo.consultas,
        "consultas_classicas_pior_caso": 2 ** (n - 1) + 1,
    }


def teste_exaustivo_dj(n=3):
    """Testa as 2^(2^n) funções booleanas de n bits contra a classificação direta."""
    N = 2 ** n
    contagem = {"constante": 0, "balanceada": 0, "promessa violada": 0}
    for bits in range(2 ** N):
        tabela = [(bits >> x) & 1 for x in range(N)]
        uns = sum(tabela)
        esperado = ("constante" if uns in (0, N)
                    else "balanceada" if uns == N // 2
                    else "promessa violada")
        r = deutsch_jozsa(n, lambda x, t=tabela: t[x], modo="vetor")
        assert r["classificacao"] == esperado, (tabela, r["classificacao"], esperado)
        assert np.isclose(r["p0"], r["p0_analitico"]), (tabela, r["p0"], r["p0_analitico"])
        contagem[esperado] += 1
    return contagem


# ==============================================================================
# 2. BERNSTEIN-VAZIRANI (mesmo circuito do Deutsch-Jozsa, f(x) = a . x mod 2)
# ==============================================================================

def bernstein_vazirani(n, a, modo="fase"):
    """Recupera a string secreta a com UMA consulta quântica."""
    oraculo = OraculoQuantico(lambda x: produto_escalar_gf2(a, x), n, 1)
    probs = _dj_distribuicao(n, oraculo, modo)
    medido = int(np.argmax(probs))
    return medido, float(probs[medido]), oraculo.consultas


# ==============================================================================
# 3. SIMON
# ==============================================================================

def gerar_funcao_simon(n, s, rng):
    """
    Gera uma função com período s: f(x) = f(x XOR s) e rótulos distintos
    para pares distintos (2-para-1 se s != 0; 1-para-1, uma permutação, se s = 0).
    """
    N = 2 ** n
    if s == 0:
        tabela = rng.permutation(N)
    else:
        rotulos = rng.permutation(N)[: N // 2]
        tabela = np.empty(N, dtype=int)
        k = 0
        for x in range(N):
            if x < (x ^ s):                      # um representante por par {x, x^s}
                tabela[x] = tabela[x ^ s] = rotulos[k]
                k += 1
    return lambda x: int(tabela[x])


def simon_distribuicao(n, oraculo, modo="matricial"):
    """
    Uma execução do circuito de Simon (medição diferida). Devolve P(z) para o
    1º registrador. Teoria: uniforme sobre {z : z . s = 0 (mod 2)}.

    modo = "matricial": U_total = Op @ U_f @ Op, com Op = H^n (X) I^n.
    modo = "vetor":     H por reshape e oráculo como permutação.
    """
    N = 2 ** n
    psi_0 = np.zeros(N * N, dtype=complex)
    psi_0[0] = 1.0                                   # |0>^n |0>^n

    if modo == "matricial":
        Op = np.kron(produto_tensorial_paralelo([H] * n),
                     produto_tensorial_paralelo([I] * n))
        U_total = Op @ oraculo.matriz() @ Op
        assert eh_unitaria(U_total), "U_total deveria ser unitária"
        psi = U_total @ psi_0
        oraculo.consultas += 1
    elif modo == "vetor":
        psi = aplica_H(psi_0, range(n), 2 * n)
        psi = oraculo.aplicar(psi)
        psi = aplica_H(psi, range(n), 2 * n)
    else:
        raise ValueError("modo deve ser 'matricial' ou 'vetor'")

    assert esta_normalizado(psi), "estado deveria estar normalizado"
    return (np.abs(psi.reshape(N, N)) ** 2).sum(axis=1)


def simon_amostra_com_colapso(n, oraculo, rng):
    """
    Uma execução com colapso explícito:
      1. H^n no 1º registrador e U_f  ->  soma_x |x>|f(x)>
      2. mede o 2º registrador (obtém y = f(x0)); o 1º colapsa em
         (|x0> + |x0 XOR s>)/sqrt(2)
      3. H^n no 1º registrador e mede z (uniforme em {z : z . s = 0}).
    """
    N = 2 ** n
    psi = np.zeros(N * N, dtype=complex)
    psi[0] = 1.0
    psi = aplica_H(psi, range(n), 2 * n)
    psi = oraculo.aplicar(psi)

    t = psi.reshape(N, N)                            # t[x, y]
    p_y = (np.abs(t) ** 2).sum(axis=0)
    y = int(rng.choice(N, p=p_y / p_y.sum()))
    reg1 = t[:, y]
    reg1 = reg1 / np.linalg.norm(reg1)               # estado colapsado
    reg1 = aplica_H(reg1, range(n), n)
    p_z = np.abs(reg1) ** 2
    z = int(rng.choice(N, p=p_z / p_z.sum()))
    return z, y


class BaseGF2:
    """Base linearmente independente sobre GF(2), em forma escalonada reduzida."""

    def __init__(self, n):
        self.n = n
        self.base = {}                               # bit pivô -> vetor (int)

    @property
    def posto(self):
        return len(self.base)

    def inserir(self, z):
        """Insere z; devolve True se aumentou o posto (z independente da base)."""
        for p in sorted(self.base, reverse=True):
            if (z >> p) & 1:
                z ^= self.base[p]
        if z == 0:
            return False
        p = z.bit_length() - 1
        for q in self.base:                          # mantém a forma reduzida
            if (self.base[q] >> p) & 1:
                self.base[q] ^= z
        self.base[p] = z
        return True

    def solucao_nao_nula(self):
        """Com posto n-1, devolve o único s != 0 com z . s = 0 para todo z da base."""
        livres = [b for b in range(self.n) if b not in self.base]
        assert len(livres) == 1, "é preciso posto n-1"
        f = livres[0]
        s = 1 << f
        for p, v in self.base.items():
            if (v >> f) & 1:
                s |= 1 << p
        return s


def simon_resolver(n, f_oracle, rng, modo="vetor", colapso=False, max_iter=None):
    """
    Algoritmo de Simon completo: amostra z até obter n-1 vetores independentes,
    resolve z . s = 0 em GF(2) e verifica classicamente f(0) == f(s).
    Se a verificação falhar, f é 1-para-1 e s = 0.
    """
    oraculo = OraculoQuantico(f_oracle, n, n)
    max_iter = max_iter or 20 * n + 20
    base = BaseGF2(n)
    amostras = []

    if not colapso:
        probs_z = simon_distribuicao(n, oraculo, modo)
        probs_z = probs_z / probs_z.sum()
        oraculo.consultas = 0                        # cada amostra = 1 execução

    while base.posto < n - 1 and len(amostras) < max_iter:
        if colapso:
            z, _ = simon_amostra_com_colapso(n, oraculo, rng)
        else:
            z = int(rng.choice(2 ** n, p=probs_z))
            oraculo.consultas += 1
        amostras.append(z)
        base.inserir(z)

    if base.posto < n - 1:
        raise RuntimeError("max_iter atingido sem n-1 vetores independentes")

    s_candidato = base.solucao_nao_nula()
    s = s_candidato if f_oracle(0) == f_oracle(s_candidato) else 0   # verificação clássica
    return {"s": s, "amostras": amostras, "posto": base.posto,
            "consultas_quanticas": oraculo.consultas}


# ==============================================================================
# EXECUÇÃO E TESTES DEMONSTRATIVOS
# ==============================================================================

def _titulo(texto):
    print("=" * 66)
    print(f" {texto}")
    print("=" * 66)


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # --------------------------------------------------------------- DEUTSCH-JOZSA
    _titulo("1. DEUTSCH-JOZSA (n = 2): três modos de simulação")
    casos = [
        ("Constante  f(x) = 1",        lambda x: 1),
        ("Balanceada f(x) = x % 2",    lambda x: x % 2),
        ("Violada    f(x) = [x == 0]", lambda x: 1 if x == 0 else 0),
    ]
    for nome, f in casos:
        print(nome)
        for modo in ("matricial", "vetor", "fase"):
            r = deutsch_jozsa(2, f, modo=modo)
            print(f"  [{modo:9s}] P(|00>) = {r['p0']:.4f} "
                  f"(analítico {r['p0_analitico']:.4f}) -> {r['classificacao'].upper()} "
                  f"| consultas quânticas: {r['consultas_quanticas']}")
        print()

    _titulo("2. DEUTSCH-JOZSA: teste exaustivo (n = 3, 256 funções)")
    print("  Contagem:", teste_exaustivo_dj(3))
    print("  (esperado: 2 constantes, 70 balanceadas, 184 violam a promessa)\n")

    _titulo("3. DEUTSCH (n = 1): as 4 funções")
    for tabela in ([0, 0], [1, 1], [0, 1], [1, 0]):
        r = deutsch_jozsa(1, lambda x, t=tabela: t[x], modo="matricial")
        print(f"  f = {tabela} -> {r['classificacao']}")
    print()

    # ------------------------------------------------------- BERNSTEIN-VAZIRANI
    _titulo("4. BERNSTEIN-VAZIRANI (n = 5, a = 10110)")
    a_secreto = 0b10110
    for modo in ("matricial", "vetor", "fase"):
        medido, p, q = bernstein_vazirani(5, a_secreto, modo=modo)
        print(f"  [{modo:9s}] a medido = {medido:05b} (P = {p:.4f}), "
              f"consultas quânticas = {q}")
    print("  Clássico: seriam necessárias n = 5 consultas.\n")

    # ------------------------------------------------------------------ SIMON
    _titulo("5. SIMON (n = 2): distribuição de z, exemplo original")
    secret_s = 3
    f_simon = lambda x: min(x, x ^ secret_s)         # 2-para-1 com período s = 3
    for modo in ("matricial", "vetor"):
        probs_s = simon_distribuicao(2, OraculoQuantico(f_simon, 2, 2), modo=modo)
        print(f"  [{modo}] período s = {secret_s} ('{secret_s:02b}')")
        for z in range(4):
            print(f"    z = {z:02b} | P = {probs_s[z]:.4f} | z . s (mod 2) = "
                  f"{produto_escalar_gf2(z, secret_s)}")
        esperado = np.array([1 / 2 if produto_escalar_gf2(z, secret_s) == 0 else 0.0
                             for z in range(4)])
        assert np.allclose(probs_s, esperado), "distribuição diferente da teórica"
    print()

    _titulo("6. SIMON completo: recuperando s (amostragem + GF(2))")
    for n, s_real in [(4, 0b1011), (6, 0b101101), (5, 0b00000)]:
        f = gerar_funcao_simon(n, s_real, rng)
        for colapso in (False, True):
            r = simon_resolver(n, f, rng, modo="vetor", colapso=colapso)
            assert r["s"] == s_real
            print(f"  n = {n} | s real = {s_real:0{n}b} | s encontrado = {r['s']:0{n}b} | "
                  f"colapso = {str(colapso):5s} | execuções quânticas = "
                  f"{r['consultas_quanticas']:2d} | amostras z = "
                  f"{[format(z, f'0{n}b') for z in r['amostras']]}")
    print()
    print("  Complexidade de consultas: Simon usa O(n); classicamente Omega(2^(n/2)).")
    print("  Ex.: n = 40 -> ~40 execuções quânticas vs ~2^20 (≈ 10^6) consultas clássicas;")
    print("  em n pequeno a vantagem é invisível, e ela cresce exponencialmente com n.")