# Mathematical foundations

This living document records the notation and identities used by MatrixMind.

## Notation
- Vectors: $\\mathbf{x}$; matrices: $A$; transpose: $A^T$.
- Frobenius norm: $\\|A\\|_F$; spectral norm: $\\|A\\|_2$.
- Unless stated otherwise, matrices are real-valued.

## Linear transformations
A matrix $A\\in\\mathbb{R}^{m\\times n}$ maps $\\mathbf{x}\\in\\mathbb{R}^n$ to $A\\mathbf{x}\\in\\mathbb{R}^m$. Its columns are the images of standard basis vectors.

## Eigenvalues
A nonzero vector $\\mathbf{v}$ is an eigenvector if $A\\mathbf{v}=\\lambda\\mathbf{v}$. For real symmetric A, the spectral theorem gives $A=Q\\Lambda Q^T$, where Q is orthogonal and Lambda is real diagonal.

## Singular value decomposition
For $A\\in\\mathbb{R}^{m\\times n}$, $A=U\\Sigma V^T$. The rank-k approximation is $A_k=U_k\\Sigma_kV_k^T$. In exact arithmetic, the Eckart–Young–Mirsky theorem establishes its optimality among rank-k approximations in spectral and Frobenius norms.

## PCA convention
Data is samples by features, $X\\in\\mathbb{R}^{n\\times d}$. After column-centering to $X_c$, sample covariance is $C=\\frac{1}{n-1}X_c^TX_c$. PCA directions are eigenvectors of C, equivalently right singular vectors of centered X. Component signs are not unique.

## Numerical validation
For an approximate eigenpair, inspect $r=\\|A\\mathbf{v}-\\lambda\\mathbf{v}\\|_2$. For a decomposition, inspect reconstruction and orthogonality residuals. A small residual supports numerical consistency but does not prove suitability for every problem.
