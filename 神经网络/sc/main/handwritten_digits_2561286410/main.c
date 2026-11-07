#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#define PATH_SEP '\\'
#define mkdir_one(path) _mkdir(path)
#else
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#define PATH_SEP '/'
#define mkdir_one(path) mkdir(path, 0755)
#endif

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define PROJECT_NAME "handwritten_digits_2561286410"
#define INPUT_SIZE 256
#define HIDDEN1_SIZE 128
#define HIDDEN2_SIZE 64
#define OUTPUT_SIZE 10
#define IMAGE_BYTES 256
#define EPOCHS 80
#define BATCH_SIZE 32
#define LEARNING_RATE 0.0015
#define ADAM_BETA1 0.9
#define ADAM_BETA2 0.999
#define ADAM_EPS 1e-8

typedef struct Dataset
{
	size_t count;
	double* x;
	uint8_t* y;
	char (*paths)[PATH_MAX];
}
Dataset;

static double W1[HIDDEN1_SIZE][INPUT_SIZE], B1[HIDDEN1_SIZE];
static double W2[HIDDEN2_SIZE][HIDDEN1_SIZE], B2[HIDDEN2_SIZE];
static double W3[OUTPUT_SIZE][HIDDEN2_SIZE], B3[OUTPUT_SIZE];

static double gW1[HIDDEN1_SIZE][INPUT_SIZE], gB1[HIDDEN1_SIZE];
static double gW2[HIDDEN2_SIZE][HIDDEN1_SIZE], gB2[HIDDEN2_SIZE];
static double gW3[OUTPUT_SIZE][HIDDEN2_SIZE], gB3[OUTPUT_SIZE];

static double mW1[HIDDEN1_SIZE][INPUT_SIZE], mB1[HIDDEN1_SIZE];
static double mW2[HIDDEN2_SIZE][HIDDEN1_SIZE], mB2[HIDDEN2_SIZE];
static double mW3[OUTPUT_SIZE][HIDDEN2_SIZE], mB3[OUTPUT_SIZE];

static double vW1[HIDDEN1_SIZE][INPUT_SIZE], vB1[HIDDEN1_SIZE];
static double vW2[HIDDEN2_SIZE][HIDDEN1_SIZE], vB2[HIDDEN2_SIZE];
static double vW3[OUTPUT_SIZE][HIDDEN2_SIZE], vB3[OUTPUT_SIZE];

static int get_exe_dir(char* out_dir, size_t out_dir_size)
{
	if (out_dir == NULL || out_dir_size == 0)
	{
		return 0;
	}

#ifdef _WIN32
	DWORD len = GetModuleFileNameA(NULL, out_dir, (DWORD)out_dir_size);
	if (len == 0 || len >= out_dir_size)
	{
		return 0;
	}
#else
	ssize_t len = readlink("/proc/self/exe", out_dir, out_dir_size - 1);
	if (len <= 0 || (size_t)len >= out_dir_size)
	{
		return 0;
	}
	out_dir[len] = '\0';
#endif

	char* last_slash = strrchr(out_dir, '/');
	char* last_backslash = strrchr(out_dir, '\\');
	char* last_sep = last_slash;
	if (last_backslash != NULL && (last_sep == NULL || last_backslash > last_sep))
	{
		last_sep = last_backslash;
	}
	if (last_sep == NULL)
	{
		return 0;
	}
	*last_sep = '\0';
	return 1;
}

static int join_path(char* result, size_t result_size, const char* dir, const char* name)
{
	return snprintf(result, result_size, "%s%c%s", dir, PATH_SEP, name) < (int)result_size;
}

static int prepare_output_dir(char* output_dir, size_t output_dir_size)
{
	char exe_dir[PATH_MAX];
	if (!get_exe_dir(exe_dir, sizeof(exe_dir)))
	{
		return 0;
	}
	if (!join_path(output_dir, output_dir_size, exe_dir, "output"))
	{
		return 0;
	}
	mkdir_one(output_dir);
	return 1;
}

static double uniform01(void)
{
	return ((double)rand() + 1.0) / ((double)RAND_MAX + 2.0);
}

static double rand_normal(void)
{
	double u1 = uniform01();
	double u2 = uniform01();
	return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static void initialize_model(void)
{
	srand(56);
	double scale1 = sqrt(2.0 / INPUT_SIZE);
	double scale2 = sqrt(2.0 / HIDDEN1_SIZE);
	double scale3 = sqrt(2.0 / HIDDEN2_SIZE);

	for (int i = 0; i < HIDDEN1_SIZE; i++)
	{
		B1[i] = 0.0;
		for (int j = 0; j < INPUT_SIZE; j++)
		{
			W1[i][j] = rand_normal() * scale1;
		}
	}
	for (int i = 0; i < HIDDEN2_SIZE; i++)
	{
		B2[i] = 0.0;
		for (int j = 0; j < HIDDEN1_SIZE; j++)
		{
			W2[i][j] = rand_normal() * scale2;
		}
	}
	for (int i = 0; i < OUTPUT_SIZE; i++)
	{
		B3[i] = 0.0;
		for (int j = 0; j < HIDDEN2_SIZE; j++)
		{
			W3[i][j] = rand_normal() * scale3;
		}
	}
}

static int file_sample_count(const char* path, size_t* count)
{
	FILE* file = fopen(path, "rb");
	if (file == NULL)
	{
		*count = 0;
		return 1;
	}
	if (fseek(file, 0, SEEK_END) != 0)
	{
		fclose(file);
		return 0;
	}
	long size = ftell(file);
	fclose(file);
	if (size < 0 || (size % IMAGE_BYTES) != 0)
	{
		return 0;
	}
	*count = (size_t)size / IMAGE_BYTES;
	return 1;
}

static int count_dataset_files(const char* input_dir, const char* suffix, size_t* total)
{
	*total = 0;
	for (int label = 0; label < OUTPUT_SIZE; label++)
	{
		char filename[64];
		char path[PATH_MAX];
		size_t count = 0;
		snprintf(filename, sizeof(filename), "%d_%s.bin", label, suffix);
		if (!join_path(path, sizeof(path), input_dir, filename))
		{
			return 0;
		}
		if (!file_sample_count(path, &count))
		{
			printf("输入文件尺寸非法：%s\n", path);
			return 0;
		}
		*total += count;
	}
	return 1;
}

static void normalize_image(double* dst, const uint8_t* src)
{
	for (int i = 0; i < INPUT_SIZE; i++)
	{
		dst[i] = (255.0 - (double)src[i]) / 255.0;
	}
}

static int read_paths(const char* path, Dataset* dataset, size_t offset, size_t expected_count)
{
	FILE* file = fopen(path, "r");
	if (file == NULL)
	{
		for (size_t i = 0; i < expected_count; i++)
		{
			snprintf(dataset->paths[offset + i], PATH_MAX, "unknown_%zu.png", offset + i);
		}
		return 1;
	}

	char line[PATH_MAX];
	size_t index = 0;
	while (index < expected_count && fgets(line, sizeof(line), file) != NULL)
	{
		size_t len = strlen(line);
		while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
		{
			line[--len] = '\0';
		}
		snprintf(dataset->paths[offset + index], PATH_MAX, "%s", line);
		index++;
	}
	fclose(file);

	while (index < expected_count)
	{
		snprintf(dataset->paths[offset + index], PATH_MAX, "unknown_%zu.png", offset + index);
		index++;
	}
	return 1;
}

static int load_label_file(const char* path, uint8_t label, Dataset* dataset, size_t* offset)
{
	FILE* file = fopen(path, "rb");
	if (file == NULL)
	{
		return 1;
	}

	uint8_t buffer[IMAGE_BYTES];
	while (fread(buffer, 1, IMAGE_BYTES, file) == IMAGE_BYTES)
	{
		normalize_image(dataset->x + (*offset) * INPUT_SIZE, buffer);
		dataset->y[*offset] = label;
		(*offset)++;
	}
	if (!feof(file))
	{
		fclose(file);
		return 0;
	}
	fclose(file);
	return 1;
}

static int load_dataset(const char* input_dir, const char* suffix, int with_paths, Dataset* dataset)
{
	size_t total = 0;
	if (!count_dataset_files(input_dir, suffix, &total))
	{
		return 0;
	}

	dataset->count = total;
	dataset->x = (double*)calloc(total * INPUT_SIZE, sizeof(double));
	dataset->y = (uint8_t*)calloc(total, sizeof(uint8_t));
	dataset->paths = NULL;
	if (with_paths)
	{
		dataset->paths = (char (*)[PATH_MAX])calloc(total, PATH_MAX);
	}
	if (dataset->x == NULL || dataset->y == NULL || (with_paths && dataset->paths == NULL))
	{
		return 0;
	}

	size_t offset = 0;
	for (int label = 0; label < OUTPUT_SIZE; label++)
	{
		char bin_name[64];
		char bin_path[PATH_MAX];
		size_t before = offset;

		snprintf(bin_name, sizeof(bin_name), "%d_%s.bin", label, suffix);
		if (!join_path(bin_path, sizeof(bin_path), input_dir, bin_name))
		{
			return 0;
		}
		if (!load_label_file(bin_path, (uint8_t)label, dataset, &offset))
		{
			printf("读取输入文件失败：%s\n", bin_path);
			return 0;
		}

		if (with_paths)
		{
			char dir_name[64];
			char dir_path[PATH_MAX];
			snprintf(dir_name, sizeof(dir_name), "%d_predict_dir.txt", label);
			if (!join_path(dir_path, sizeof(dir_path), input_dir, dir_name))
			{
				return 0;
			}
			if (!read_paths(dir_path, dataset, before, offset - before))
			{
				return 0;
			}
		}
	}

	return offset == total;
}

static void free_dataset(Dataset* dataset)
{
	free(dataset->x);
	free(dataset->y);
	free(dataset->paths);
	dataset->x = NULL;
	dataset->y = NULL;
	dataset->paths = NULL;
	dataset->count = 0;
}

static void forward(const double* x, double* z1, double* a1, double* z2, double* a2, double* logits, double* probs)
{
	for (int i = 0; i < HIDDEN1_SIZE; i++)
	{
		double sum = B1[i];
		for (int j = 0; j < INPUT_SIZE; j++)
		{
			sum += W1[i][j] * x[j];
		}
		z1[i] = sum;
		a1[i] = sum > 0.0 ? sum : 0.0;
	}

	for (int i = 0; i < HIDDEN2_SIZE; i++)
	{
		double sum = B2[i];
		for (int j = 0; j < HIDDEN1_SIZE; j++)
		{
			sum += W2[i][j] * a1[j];
		}
		z2[i] = sum;
		a2[i] = sum > 0.0 ? sum : 0.0;
	}

	double max_logit = -1e300;
	for (int i = 0; i < OUTPUT_SIZE; i++)
	{
		double sum = B3[i];
		for (int j = 0; j < HIDDEN2_SIZE; j++)
		{
			sum += W3[i][j] * a2[j];
		}
		logits[i] = sum;
		if (sum > max_logit)
		{
			max_logit = sum;
		}
	}

	double exp_sum = 0.0;
	for (int i = 0; i < OUTPUT_SIZE; i++)
	{
		probs[i] = exp(logits[i] - max_logit);
		exp_sum += probs[i];
	}
	for (int i = 0; i < OUTPUT_SIZE; i++)
	{
		probs[i] /= exp_sum;
	}
}

static int argmax(const double* values, int count)
{
	int best = 0;
	for (int i = 1; i < count; i++)
	{
		if (values[i] > values[best])
		{
			best = i;
		}
	}
	return best;
}

static double add_sample_gradient(const double* x, uint8_t label)
{
	double z1[HIDDEN1_SIZE], a1[HIDDEN1_SIZE];
	double z2[HIDDEN2_SIZE], a2[HIDDEN2_SIZE];
	double logits[OUTPUT_SIZE], probs[OUTPUT_SIZE];
	double dz3[OUTPUT_SIZE];
	double dz2[HIDDEN2_SIZE];
	double dz1[HIDDEN1_SIZE];

	forward(x, z1, a1, z2, a2, logits, probs);
	double loss = -log(probs[label] + 1e-12);

	for (int i = 0; i < OUTPUT_SIZE; i++)
	{
		dz3[i] = probs[i] - (i == label ? 1.0 : 0.0);
		gB3[i] += dz3[i];
		for (int j = 0; j < HIDDEN2_SIZE; j++)
		{
			gW3[i][j] += dz3[i] * a2[j];
		}
	}

	for (int i = 0; i < HIDDEN2_SIZE; i++)
	{
		double da = 0.0;
		for (int j = 0; j < OUTPUT_SIZE; j++)
		{
			da += W3[j][i] * dz3[j];
		}
		dz2[i] = z2[i] > 0.0 ? da : 0.0;
		gB2[i] += dz2[i];
		for (int j = 0; j < HIDDEN1_SIZE; j++)
		{
			gW2[i][j] += dz2[i] * a1[j];
		}
	}

	for (int i = 0; i < HIDDEN1_SIZE; i++)
	{
		double da = 0.0;
		for (int j = 0; j < HIDDEN2_SIZE; j++)
		{
			da += W2[j][i] * dz2[j];
		}
		dz1[i] = z1[i] > 0.0 ? da : 0.0;
		gB1[i] += dz1[i];
		for (int j = 0; j < INPUT_SIZE; j++)
		{
			gW1[i][j] += dz1[i] * x[j];
		}
	}

	return loss;
}

static void zero_gradients(void)
{
	memset(gW1, 0, sizeof(gW1));
	memset(gB1, 0, sizeof(gB1));
	memset(gW2, 0, sizeof(gW2));
	memset(gB2, 0, sizeof(gB2));
	memset(gW3, 0, sizeof(gW3));
	memset(gB3, 0, sizeof(gB3));
}

static void adam_update_array(double* p, double* g, double* m, double* v, size_t count, double inv_batch, double b1_pow, double b2_pow)
{
	for (size_t i = 0; i < count; i++)
	{
		double grad = g[i] * inv_batch;
		m[i] = ADAM_BETA1 * m[i] + (1.0 - ADAM_BETA1) * grad;
		v[i] = ADAM_BETA2 * v[i] + (1.0 - ADAM_BETA2) * grad * grad;
		double m_hat = m[i] / (1.0 - b1_pow);
		double v_hat = v[i] / (1.0 - b2_pow);
		p[i] -= LEARNING_RATE * m_hat / (sqrt(v_hat) + ADAM_EPS);
		g[i] = 0.0;
	}
}

static void adam_update(size_t batch_count, int step)
{
	double inv_batch = 1.0 / (double)batch_count;
	double b1_pow = pow(ADAM_BETA1, (double)step);
	double b2_pow = pow(ADAM_BETA2, (double)step);

	adam_update_array(&W1[0][0], &gW1[0][0], &mW1[0][0], &vW1[0][0], HIDDEN1_SIZE * INPUT_SIZE, inv_batch, b1_pow, b2_pow);
	adam_update_array(B1, gB1, mB1, vB1, HIDDEN1_SIZE, inv_batch, b1_pow, b2_pow);
	adam_update_array(&W2[0][0], &gW2[0][0], &mW2[0][0], &vW2[0][0], HIDDEN2_SIZE * HIDDEN1_SIZE, inv_batch, b1_pow, b2_pow);
	adam_update_array(B2, gB2, mB2, vB2, HIDDEN2_SIZE, inv_batch, b1_pow, b2_pow);
	adam_update_array(&W3[0][0], &gW3[0][0], &mW3[0][0], &vW3[0][0], OUTPUT_SIZE * HIDDEN2_SIZE, inv_batch, b1_pow, b2_pow);
	adam_update_array(B3, gB3, mB3, vB3, OUTPUT_SIZE, inv_batch, b1_pow, b2_pow);
}

static void shuffle_indices(size_t* indices, size_t count)
{
	for (size_t i = count - 1; i > 0; i--)
	{
		size_t j = (size_t)(rand() % (int)(i + 1));
		size_t tmp = indices[i];
		indices[i] = indices[j];
		indices[j] = tmp;
	}
}

static double evaluate_loss_accuracy(const Dataset* dataset, double* accuracy)
{
	double z1[HIDDEN1_SIZE], a1[HIDDEN1_SIZE];
	double z2[HIDDEN2_SIZE], a2[HIDDEN2_SIZE];
	double logits[OUTPUT_SIZE], probs[OUTPUT_SIZE];
	size_t correct = 0;
	double loss = 0.0;

	if (dataset->count == 0)
	{
		*accuracy = 0.0;
		return 0.0;
	}

	for (size_t i = 0; i < dataset->count; i++)
	{
		forward(dataset->x + i * INPUT_SIZE, z1, a1, z2, a2, logits, probs);
		loss += -log(probs[dataset->y[i]] + 1e-12);
		correct += (argmax(probs, OUTPUT_SIZE) == dataset->y[i]);
	}

	*accuracy = (double)correct / (double)dataset->count;
	return loss / (double)dataset->count;
}

static int train_model(const Dataset* train, const Dataset* predict, const char* train_log_path)
{
	FILE* log_file = fopen(train_log_path, "w");
	if (log_file == NULL)
	{
		return 0;
	}
	fprintf(log_file, "i,diff\n");

	size_t* indices = (size_t*)malloc(train->count * sizeof(size_t));
	if (indices == NULL)
	{
		fclose(log_file);
		return 0;
	}
	for (size_t i = 0; i < train->count; i++)
	{
		indices[i] = i;
	}

	int step = 0;
	double train_accuracy = 0.0;
	double train_loss = evaluate_loss_accuracy(train, &train_accuracy);
	fprintf(log_file, "0,%.17g\n", train_loss);

	for (int epoch = 1; epoch <= EPOCHS; epoch++)
	{
		shuffle_indices(indices, train->count);
		for (size_t start = 0; start < train->count; start += BATCH_SIZE)
		{
			size_t end = start + BATCH_SIZE;
			if (end > train->count)
			{
				end = train->count;
			}
			zero_gradients();
			for (size_t pos = start; pos < end; pos++)
			{
				size_t sample_index = indices[pos];
				add_sample_gradient(train->x + sample_index * INPUT_SIZE, train->y[sample_index]);
			}
			step++;
			adam_update(end - start, step);
		}

		double predict_accuracy = 0.0;
		train_loss = evaluate_loss_accuracy(train, &train_accuracy);
		(void)evaluate_loss_accuracy(predict, &predict_accuracy);
		fprintf(log_file, "%d,%.17g\n", epoch, train_loss);
		if (epoch == 1 || epoch % 10 == 0 || epoch == EPOCHS)
		{
			printf(
				"训练进度：%d/%d，误差：%.8f，训练准确率：%.2f%%，推理集准确率：%.2f%%\n",
				epoch,
				EPOCHS,
				train_loss,
				100.0 * train_accuracy,
				100.0 * predict_accuracy
			);
		}
	}

	free(indices);
	fclose(log_file);
	return 1;
}

static int write_predictions(const Dataset* dataset, const char* path)
{
	FILE* file = fopen(path, "w");
	if (file == NULL)
	{
		return 0;
	}
	fprintf(file, "路径,预测值,置信度\n");

	double z1[HIDDEN1_SIZE], a1[HIDDEN1_SIZE];
	double z2[HIDDEN2_SIZE], a2[HIDDEN2_SIZE];
	double logits[OUTPUT_SIZE], probs[OUTPUT_SIZE];
	for (size_t i = 0; i < dataset->count; i++)
	{
		forward(dataset->x + i * INPUT_SIZE, z1, a1, z2, a2, logits, probs);
		int prediction = argmax(probs, OUTPUT_SIZE);
		fprintf(file, "%s,%d,%.10g\n", dataset->paths ? dataset->paths[i] : "", prediction, probs[prediction]);
	}

	fclose(file);
	return 1;
}

static void write_layer_text(FILE* file, int layer_index, int in_size, int out_size, const double* weights, const double* biases, const char* activation_name)
{
	fprintf(file, "layer %d:\n", layer_index);
	fprintf(file, "    in: %d\n", in_size);
	fprintf(file, "    out: %d\n", out_size);
	fprintf(file, "    w:\n");
	for (int row = 0; row < out_size; row++)
	{
		fprintf(file, "        ");
		for (int col = 0; col < in_size; col++)
		{
			fprintf(file, "%10.3e", weights[row * in_size + col]);
			fprintf(file, " ");
		}
		fprintf(file, "%10.3e\n", biases[row]);
	}
	fprintf(file, "    activate: %s\n", activation_name);
	fprintf(file, "\n");
}

static int write_model_text(const char* path)
{
	FILE* file = fopen(path, "w");
	if (file == NULL)
	{
		return 0;
	}
	write_layer_text(file, 0, INPUT_SIZE, HIDDEN1_SIZE, &W1[0][0], B1, "relu激励函数");
	write_layer_text(file, 1, HIDDEN1_SIZE, HIDDEN2_SIZE, &W2[0][0], B2, "relu激励函数");
	write_layer_text(file, 2, HIDDEN2_SIZE, OUTPUT_SIZE, &W3[0][0], B3, "softmax归一化函数");
	fclose(file);
	return 1;
}

static int write_model_raw(const char* path)
{
	FILE* file = fopen(path, "wb");
	if (file == NULL)
	{
		return 0;
	}
	uint32_t dims[4] = {INPUT_SIZE, HIDDEN1_SIZE, HIDDEN2_SIZE, OUTPUT_SIZE};
	fwrite("HDNN", 1, 4, file);
	fwrite(dims, sizeof(uint32_t), 4, file);
	fwrite(W1, sizeof(double), HIDDEN1_SIZE * INPUT_SIZE, file);
	fwrite(B1, sizeof(double), HIDDEN1_SIZE, file);
	fwrite(W2, sizeof(double), HIDDEN2_SIZE * HIDDEN1_SIZE, file);
	fwrite(B2, sizeof(double), HIDDEN2_SIZE, file);
	fwrite(W3, sizeof(double), OUTPUT_SIZE * HIDDEN2_SIZE, file);
	fwrite(B3, sizeof(double), OUTPUT_SIZE, file);
	fclose(file);
	return 1;
}

int main(void)
{
	char exe_dir[PATH_MAX];
	char input_dir[PATH_MAX];
	char output_dir[PATH_MAX];
	char train_log_path[PATH_MAX];
	char predict_path[PATH_MAX];
	char weight_text_path[PATH_MAX];
	char weight_raw_path[PATH_MAX];
	Dataset train = {0, NULL, NULL, NULL};
	Dataset predict = {0, NULL, NULL, NULL};

	if (!get_exe_dir(exe_dir, sizeof(exe_dir)) || !join_path(input_dir, sizeof(input_dir), exe_dir, "input"))
	{
		puts("运行目录解析失败");
		return 1;
	}

	if (!load_dataset(input_dir, "test", 0, &train) || !load_dataset(input_dir, "predict", 1, &predict))
	{
		puts("读取数据失败，请先运行 resource/handwritten_digits_2561286410/transform.py");
		free_dataset(&train);
		free_dataset(&predict);
		return 1;
	}

	if (train.count == 0 || predict.count == 0)
	{
		printf("数据量不足：train=%zu predict=%zu，请先运行 fetch.py、resize.py、transform.py\n", train.count, predict.count);
		free_dataset(&train);
		free_dataset(&predict);
		return 1;
	}

	if (!prepare_output_dir(output_dir, sizeof(output_dir)))
	{
		puts("输出目录创建失败");
		free_dataset(&train);
		free_dataset(&predict);
		return 1;
	}

	join_path(train_log_path, sizeof(train_log_path), output_dir, "train.csv");
	join_path(predict_path, sizeof(predict_path), output_dir, "result_predict_" PROJECT_NAME ".csv");
	join_path(weight_text_path, sizeof(weight_text_path), output_dir, "result_weight_" PROJECT_NAME ".txt");
	join_path(weight_raw_path, sizeof(weight_raw_path), output_dir, "result_weight_" PROJECT_NAME "_raw.bin");

	printf("训练样本：%zu，推理样本：%zu\n", train.count, predict.count);
	puts("创建 256-128-64-10 前馈神经网络");
	initialize_model();

	if (!train_model(&train, &predict, train_log_path))
	{
		puts("训练失败");
		free_dataset(&train);
		free_dataset(&predict);
		return 1;
	}

	if (!write_predictions(&predict, predict_path))
	{
		puts("推理结果写出失败");
	}
	write_model_text(weight_text_path);
	write_model_raw(weight_raw_path);

	double train_accuracy = 0.0;
	double predict_accuracy = 0.0;
	double train_loss = evaluate_loss_accuracy(&train, &train_accuracy);
	double predict_loss = evaluate_loss_accuracy(&predict, &predict_accuracy);
	printf("训练完成：train_loss=%.8f train_acc=%.2f%% predict_loss=%.8f predict_acc=%.2f%%\n", train_loss, 100.0 * train_accuracy, predict_loss, 100.0 * predict_accuracy);
	printf("输出目录：%s\n", output_dir);

	free_dataset(&train);
	free_dataset(&predict);
	return 0;
}
