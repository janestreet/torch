open Base
open Torch

let%expect_test "map visits every full batch once and train_batch wraps by batch" =
  let train = Tensor.of_int1 [| 0; 1; 2; 3; 4; 5 |] in
  let test = Tensor.of_int1 [| 6; 7; 8; 9 |] in
  let dataset : Dataset_helper.t =
    { train_images = train; train_labels = train; test_images = test; test_labels = test }
  in
  let mapped =
    Dataset_helper.map dataset ~batch_size:2 ~f:(fun _ ~batch_images ~batch_labels ->
      batch_images, batch_labels)
  in
  let print t = Stdio.print_s [%sexp (Tensor.to_int1_exn t : int array)] in
  print mapped.train_images;
  print mapped.test_labels;
  [%expect
    {|
    (0 1 2 3 4 5)
    (6 7 8 9)
    |}];
  let print_batch batch_size batch_idx =
    let images, _ = Dataset_helper.train_batch dataset ~batch_size ~batch_idx in
    print images
  in
  print_batch 6 0;
  print_batch 2 3;
  print_batch 4 1;
  [%expect
    {|
    (0 1 2 3 4 5)
    (0 1)
    (0 1 2 3)
    |}]
;;
