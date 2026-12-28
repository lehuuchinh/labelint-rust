# labelint: kiểm tra dataset thị giác máy tính

[English](../../README.md) | **Tiếng Việt**

labelint tìm lỗi trong dataset ảnh trước khi bạn mang đi huấn luyện. Công cụ
đọc được dataset phát hiện vật thể ở định dạng YOLO, COCO, Pascal VOC và CSV,
file của CVAT, Label Studio và LabelMe, mask cho bài toán phân đoạn ngữ nghĩa
(semantic segmentation), video theo dõi đối tượng ở định dạng MOT, cùng dataset
phân loại ảnh xếp theo thư mục lớp hoặc ghi trong file CSV. Đây là một file
chạy duy nhất, không cần GPU và không cần cài gì thêm.

Những lỗi này thường không làm chương trình huấn luyện dừng lại, nên rất khó
nhận ra:

- **Nhãn sai:** tọa độ chưa chuẩn hóa về khoảng 0 đến 1, mã lớp không tồn tại,
  khung nằm ngoài ảnh, hai khung trùng nhau. Có trường hợp Ultralytics bỏ qua
  luôn cả ảnh.
- **Thiếu file:** có nhãn mà không có ảnh, có ảnh mà không có nhãn, ảnh JPEG bị
  cắt cụt.
- **Lộ dữ liệu:** cùng một ảnh, hoặc một bản sao đã đổi kích thước, cắt bớt hay
  lật ngang, nằm ở cả tập train lẫn tập val. Khi đó điểm val cao hơn thực tế.
- **Track trong video:** một ID gắn cho hai khung trong cùng một khung hình,
  một vật đổi lớp giữa chừng, hoặc khung nhảy sang vật khác (ID bị đổi). Áp dụng
  cho MOT và CVAT for video.

## Cài đặt

```sh
pip install labelint
```

Nếu dùng Rust thì chạy `cargo install labelint`. Bạn cũng có thể tải file chạy
sẵn ở [trang phát hành](https://github.com/lehuuchinh/labelint-rust/releases/latest).

## Chạy lần đầu

```sh
labelint lint duong/dan/toi/dataset --deep
```

Đường dẫn có thể là thư mục dataset, file `data.yaml` của YOLO hoặc file
`.json` của COCO. Tùy chọn `--deep` đọc từng ảnh để tìm ảnh hỏng, ảnh trùng và
ảnh lộ giữa các tập. Nếu bỏ tùy chọn này, labelint chạy nhanh hơn nhưng không
so sánh nội dung ảnh.

Mỗi lỗi gồm mức độ, tên quy tắc, mô tả và vị trí cần sửa:

```text
error[class-out-of-range]: class id 2 is not defined; valid ids are 0..=1
  --> tests/fixtures/broken/labels/train/a.txt:2
```

Ở đây, dòng 2 của file `a.txt` ghi lớp số 2, trong khi dataset chỉ có lớp 0 và
lớp 1. Có ba mức độ:

| Mức độ | Ý nghĩa |
|---|---|
| `error` | Gần như chắc chắn là lỗi, nên sửa trước khi huấn luyện. |
| `warning` | Đáng nghi, nên xem lại. |
| `note` | Thông tin thêm. |

Muốn xem lỗi ngay trên ảnh, hãy xuất báo cáo HTML rồi mở bằng trình duyệt:

```sh
labelint lint duong/dan/toi/dataset --deep --output html --output-file report.html
```

Lệnh `labelint rules TEN-QUY-TAC` giải thích một quy tắc và cách sửa, ví dụ
`labelint rules split-leakage`.

## Chia lại tập mà không bị lộ ảnh

```sh
labelint split duong/dan/toi/dataset --ratios 0.8,0.1,0.1
```

Lệnh này giữ tỉ lệ các lớp ở mỗi tập, đồng thời xếp các ảnh gần giống nhau vào
cùng một tập, chẳng hạn các khung hình của một video. Kết quả là các file
`train.txt`, `val.txt` và `test.txt` để khai báo trong `data.yaml`.

## Xem thêm

- [README tiếng Anh](../../README.md): toàn bộ lệnh, danh sách quy tắc, cách
  dùng với GitHub Actions và pre-commit.
- [Dataset phân loại ảnh](../classification.md) (tiếng Anh).
- [Báo lỗi hoặc góp ý](https://github.com/lehuuchinh/labelint-rust/issues). Bạn
  có thể viết bằng tiếng Việt.
- [Những việc đang cần người làm](https://github.com/lehuuchinh/labelint-rust/issues/173) (tiếng Anh): xếp
  theo thứ bạn biết, có việc không cần viết code. Đây là pull request đầu tiên
  của bạn cũng không sao, cứ hỏi bằng tiếng Việt.
