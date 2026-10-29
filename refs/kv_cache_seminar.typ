#set document(title: "KVキャッシュ セミナーノート")
#set page(paper: "a4", flipped: true, margin: (x: 1.6cm, y: 1.4cm))
#set text(font: ("New Computer Modern", "Hiragino Mincho ProN"), size: 10pt, lang: "ja")
#set par(leading: 0.7em, spacing: 0.9em)
#show math.equation: set text(font: ("New Computer Modern Math", "Hiragino Mincho ProN"))
#show heading.where(level: 1): it => text(font: ("New Computer Modern", "Hiragino Kaku Gothic ProN"), size: 20pt, weight: "bold", fill: rgb("#1f3a8a"), it.body)

#let softmax = math.op("softmax")
#let red = rgb("#c62828")
#let imp(body) = text(fill: red, body)
#let label(body) = text(font: ("New Computer Modern", "Hiragino Kaku Gothic ProN"), weight: "bold", body)
#let note(body) = text(size: 8.5pt, fill: luma(90), body)
#let two-columns(left, right) = grid(
  columns: (1fr, 1fr),
  column-gutter: 0pt,
  inset: (x: 12pt),
  stroke: (x, y) => if x == 0 { (right: 0.6pt + luma(120)) },
  left, right,
)

= 学習と並列性

#two-columns[
  #label[Def]
  - 文：$w_1, dots, w_(n+1)$（教師データの1つ）
  - 問題 $i$：$w_1, dots, w_i -> w_(i+1)$ #h(0.5em) $(i = 1, dots, n)$
  - 層 $ell = 1, dots, L$
  - $x_i^((1)) in RR^d$：$w_i$ の Positional Encoded Embedding（はじめの層への入力）
  - 第 $ell$ 層について
    $ W_Q, W_K in RR^(d times d_k), quad W_V in RR^(d times d_v) $
    $ q_i := x_i W_Q, quad k_i := x_i W_K, quad v_i := x_i W_V $
    $ c_(i j) := q_i k_j^top + M_(i j), quad alpha_(i j) := e^(c_(i j)) / (sum_(j'=1)^n e^(c_(i j'))), quad o_i := sum_(j=1)^n alpha_(i j) v_j $
    $ M := mat(0, -oo, -oo; dots.v, dots.down, -oo; 0, dots.c, 0), quad M_(i j) = cases(0 & (j <= i), -oo & (j > i)) $
    $ x_i^((ell+1)) := f^((ell))(x_i^((ell)), o_i^((ell))) quad #note[$f^((ell))$ は層間のいろいろ（$W_O$、残差、FFN）] $
  - $ hat(y)_i := softmax(x_i^((L+1)) underbrace(U, d times |cal(V)|)) in RR^(|cal(V)|), quad "loss" := -sum_(i=1)^n log (hat(y)_i)_(w_(i+1)) $
    #note[$(hat(y)_i)_w$ は語 $w$ の確率より、$(hat(y)_i)_(w_(i+1))$ は正しい $w_(i+1)$ への確率]
  - 行を積む：$Z_(1:r) := mat(z_1; dots.v; z_r) quad (z = x, q, k, v, o, hat(y))$
][
  #box(stroke: 1.2pt + red, inset: (x: 8pt, y: 6pt), radius: 3pt)[
    #imp[#label[Lem] #h(0.4em) $(A B)_i = A_i B$] #h(0.6em) #note[（$A_i$：$A$ の第 $i$ 行）]
  ]

  #label[Prop 1.1] #h(0.4em) $Q_(1:n) = X_(1:n) W_Q, quad K_(1:n) = X_(1:n) W_K, quad V_(1:n) = X_(1:n) W_V$

  #label[Proof] #h(0.4em) $(X_(1:n) W_Q)_i limits(=)^#imp[Lem] (X_(1:n))_i W_Q = x_i W_Q = q_i = (Q_(1:n))_i$

  #label[Prop 1.2] #h(0.4em) $O_(1:n) = softmax_"row" (Q_(1:n) K_(1:n)^top + M) V_(1:n)$

  #label[Prop 1.3] #h(0.4em) $o_i = sum_(j=1)^#imp[$i$] alpha_(i j) v_j$
  #pad(left: 1em)[
    Attn の出力 $o_i$ は $x_1$〜$x_n$ で決まる。\
    Causal Mask により、#imp[使える情報は $x_1$〜$x_i$ のみ]となる。
  ]

  #label[Prop 1.4]
  $ x_i^((ell))(w_1, dots, w_n) = x_i^((ell))(w_1, dots, w_i), quad hat(y)_i (w_1, dots, w_n) = hat(y)_i (w_1, dots, w_i) $
  #pad(left: 1em)[
    Attn 以外（LayerNorm、FF など）は、出力の $i$ 番目が入力の $i$ 番目のみで決まる。\
    よって上の Prop から、層の帰納法で従う。
  ]

  #label[Corr]
  $ hat(Y)_(1:n)(w_1, dots, w_n) = mat(hat(y)_1 (w_1); hat(y)_2 (w_1, w_2); dots.v; hat(y)_n (w_1, dots, w_n)) quad #text[$n$ 問を単独で解いた答えを積んだもの] $
  #pad(left: 1em)[$=>$ Prop 1.2 より、これが並列に計算できる]
]

#pagebreak()

= 生成と KV Cache

#two-columns[
  #label[Def]
  - $T$：位置の上限
  - $t_0$：プロンプト $w_1, dots, w_(t_0)$ の語数 $(1 <= t_0 <= T)$。長い。
  - 状態 $t$：$w_1, dots, w_t$ が確定し、入力 $w_1, dots, w_t$ に対する $hat(y)_t$ がある $(t_0 <= t <= T)$
  - $cal(C)_t := (K_(1:t)^((ell)), V_(1:t)^((ell)))_(ell = 1, dots, L)$

  #label[Prop 2.1]
  $ K_(1:t+1)^((ell)) = mat(K_(1:t)^((ell)); k_(t+1)^((ell))) quad (V_(1:t+1)^((ell)), thin Q_(1:t+1)^((ell)) "でも同様") $

  #label[Proof]
  #pad(left: 1em)[
    $forall i in {1, dots, t}$：$x_i^((ell))(w_1, dots, w_(t+1)) limits(=)^(1.4) x_i^((ell))(w_1, dots, w_t)$ #h(0.4em) #note[（$t >= i$ より）]\
    両辺に右から $W_K$ をかけて $k_i^((ell))(w_1, dots, w_(t+1)) = k_i^((ell))(w_1, dots, w_t)$
    $ therefore (K_(1:t+1)^((ell)))_i = cases((K_(1:t)^((ell)))_i & (1 <= i <= t), k_(t+1)^((ell)) & (i = t + 1) quad "(by def)") $
    #imp[$=>$ $cal(C)_t$ を使って、$K_(1:t+1) = X_(1:t+1) W_K$ を直接計算しなくていい]\
    $kappa(X_(1:t+1) W_K) = (t + 1) d^2 -> kappa(x_(t+1) W_K) = d^2$
  ]

  #label[Prop 2.2] #h(0.4em) 入力 $w_1, dots, w_(t+1)$ について、各層で
  $ (O_(1:t+1))_(t+1) = softmax(q_(t+1) K_(1:t+1)^top) V_(1:t+1) $

  #label[Proof]（添字はすべて「$1 : t+1$」）
  $
    O_(t+1) & limits(=)^(1.2) [softmax_"row" (Q K^top + M) V]_(t+1) \
    & limits(=)^#imp[Lem] [softmax_"row" (Q K^top + M)]_(t+1) V \
    & = softmax((Q K^top + M)_(t+1)) V \
    & limits(=)^#imp[Lem] softmax(underbrace(#imp[$Q_(t+1)$], 1 times d_k) underbrace(K^top, d_k times (t+1)) + M_(t+1)) underbrace(V, (t+1) times d_v)
  $
  #pad(left: 1em)[#note[$M_(t+1)$：Causal Mask の最後の行は $0 in RR^(t+1)$]]

  #imp[$=>$ $Q_(1:t)$ はキャッシュする必要がない]
][
  #label[1 step]（1トークン生成する流れ）
  #pad(left: 1em)[
    各層：
    $
      x_(t+1) & -> q_(t+1), k_(t+1), v_(t+1) \
      & -> underbrace(cal(C)_t, "read") -> K_(1:t+1), V_(1:t+1) -> underbrace(cal(C)_(t+1), "write") \
      & -> o_(t+1) \
      & -> x_(t+1)^((ell+1)) = f^((ell))(x_(t+1)^((ell)), o_(t+1)^((ell)))
    $
    $-> hat(y)_(t+1) = softmax(x_(t+1)^((L+1)) U)$
  ]

  #v(1em)
  #label[計算量]
  - $kappa(dot)$：積1回・和1回（MAC）の数（$d_k = d_v = d$）
  - $t -> t + 1$ の1ステップ（$m := t + 1$）において
    - Type A：出力の $i$ 行は入力の $i$ 行のみで決まる（Attn 以外）→ $m$ 行から1行分だけ
      $ a = overbrace(L, "#layer") (underbrace(3 d^2, #[$W_Q, W_K, W_V$]) + underbrace(d^2, W_O) + underbrace(2 d d_"ff", "FFN")) + underbrace(d |cal(V)|, U) $
    - Type B：Attn：$Q_(1:m) K_(1:m)^top in RR^(m times m) -> q_m K_(1:m)^top in RR^(1 times m)$ #h(0.4em) $(m^2 d -> m d)$
      $ b = L (underbrace(d, q_i k_j^top) + underbrace(d, alpha_(i j) v_j)) $
    → どちらも $1/m$ になる
  - 長さ $S$ まで生成
    $ kappa_"なし" tilde S^2 / 2 a + S^3 / 3 b, quad kappa_"あり" tilde S a + S^2 / 2 b quad => quad overbrace(S / 2, a "が支配的") tilde overbrace((2 S) / 3, b "が支配的") "倍" $
    $S = 4"k" -> 2000$ 倍以上
]
