Dataset download from [Lichess](https://database.lichess.org/#standard_games)  
Train Games Dataset: `2017 - February`
Validation Games Dataset: `2017 - January`

Too big for github: [chess_256f_20b_3500k_best_model](https://drive.google.com/file/d/1X90jgHz_C6z48QY59xzx-zdXZGTCdhgN/view?usp=sharing)

# Chess MCTS Rust Extension

## Installation

1. Install Rust: https://rustup.rs/
2. Install maturin: `pip install maturin`
3. Build the extension:
```bash
   cd Model/chess_mcts
   maturin develop --release
```