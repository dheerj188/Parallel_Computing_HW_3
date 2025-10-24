import matplotlib.pyplot as plt

num_threads = 48  # parallel threads

# -----------------------------
# 1️⃣ Efficiency vs Matrix Size (Leaf=256)
# -----------------------------
matrix_sizes = [1024, 2048, 4096, 8192]
time_1thread_matrix = [0.8494, 5.6479, 35.9303, 250.0713]
time_48threads_matrix = [0.7289, 1.2752, 3.0430, 12.2611]

speedup_matrix = [t1 / t48 for t1, t48 in zip(time_1thread_matrix, time_48threads_matrix)]
efficiency_matrix = [s / num_threads for s in speedup_matrix]

plt.figure(figsize=(10,5))
plt.plot(matrix_sizes, efficiency_matrix, marker='o', linestyle='-', color='green')
plt.title("Parallel Efficiency vs Matrix Size (Leaf=256)")
plt.xlabel("Matrix Size")
plt.ylabel(f"Efficiency (Speedup / {num_threads} Threads)")
plt.xticks(matrix_sizes)
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()
