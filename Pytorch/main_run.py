import os
# os.environ["VECLIB_MAXIMUM_THREADS"] = "5"
# os.environ["OPENBLAS_NUM_THREADS"] = "5"
# os.environ["NUMEXPR_NUM_THREADS"] = "5"
import time
import gc

import torch
import Algorithm.algorithm as algorithm
import data_info
import display
import CNNs.cnns as cnns
import handle_image as handle_image

torch.manual_seed(2)

# Tắt vĩnh viễn chế độ dựng đồ thị đạo hàm
torch.set_grad_enabled(False)
gc.collect()

# # 2. Giải phóng toàn bộ bộ nhớ đệm mà PyTorch đang giữ nhưng chưa dùng
# torch.cuda.empty_cache()
# torch.cuda.ipc_collect()

attributes_EN = [
    "5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes", "Bald",
    "Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair",
    "Blurry", "Brown_Hair", "Bushy_Eyebrows", "Chubby", "Double_Chin",
    "Eyeglasses", "Goatee", "Gray_Hair", "Heavy_Makeup", "High_Cheekbones",
    "Male", "Mouth_Slightly_Open", "Mustache", "Narrow_Eyes", "No_Beard",
    "Oval_Face", "Pale_Skin", "Pointy_Nose", "Receding_Hairline", "Rosy_Cheeks",
    "Sideburns", "Smiling", "Straight_Hair", "Wavy_Hair", "Wearing_Earrings",
    "Wearing_Hat", "Wearing_Lipstick", "Wearing_Necklace", "Wearing_Necktie", "Young"
]

attributes_VN = [
    "Râu lún phún", "Lông mày cánh cung", "Thu hút", "Bọng mắt", "Hói đầu",
    "Tóc mái", "Môi dày", "Mũi to", "Tóc đen", "Tóc vàng",
    "Ảnh mờ", "Tóc nâu", "Lông mày rậm", "Mũm mĩm", "Nọng cằm",
    "Đeo kính", "Râu cằm", "Tóc bạc", "Trang điểm đậm", "Gò má cao",
    "Nam giới", "Miệng hé mở", "Ria mép", "Mắt hẹp", "Không có râu",
    "Mặt trái xoan", "Da nhợt nhạt", "Mũi nhọn", "Đường chân tóc lùi", "Má hồng",
    "Tóc mai", "Cười", "Tóc thẳng", "Tóc lượn sóng", "Đeo khuyên tai",
    "Đội mũ", "Đánh son", "Đeo vòng cổ", "Đeo cà vạt", "Trẻ tuổi"
]


device = algorithm.open_gpu()
start_time = algorithm.open_clock()

# train_data, train_label, test_data, test_label = data_info.get_images(
#     device,
#     folder_paths = [
#         "/Users/nguyenhaidong/DES/AI/assets/Real Data/Woman"
#     ],
#     number_images = 15,
#     channels = 3,
#     width = 96,
#     height = 96,
#     divide = [0.0, 100.0],
#     is_shuffle = False,
#     is_flatten = False
# )

train_data, train_label, test_data, test_label = data_info.load_celeba(
    image_path = "/kaggle/working/AI-project/Pytorch/assets/LARGE_FACE/img_align_celeba",
    attribute_path = "/kaggle/working/AI-project/Pytorch/assets/LARGE_FACE/list_attr_celeba.csv",
    number_images = 100000,
    channels = 3,
    labels = ["Male"],  
    image_size = [96, 96],
    divide = [75.0, 25.0],
)

print(train_data.shape)
algorithm.close_clock_and_show_time(device, start_time, "Tổng thời gian đọc dữ liệu")

train_data = train_data.to(device)
train_label = train_label.to(device)
test_data = test_data.to(device)
test_label = test_label.to(device)

nn_cnns = cnns.CNNs(device, train_data.shape[1], 1)
it = nn_cnns.fit(
    device, train_data, train_label, batch_size = 128, max_it = 50,
    patience = 10, delta = 1e-4,
    testing_stride = 5, test_data = test_data, test_label = test_label
)
# it = 0
pred = nn_cnns.predict(device, test_data, batch_size = 64, threshold = 0.5)

algorithm.close_clock_and_show_time(device, start_time)
display.show_accuracy_rate_and_number_iterations(device, pred, test_label, it)
