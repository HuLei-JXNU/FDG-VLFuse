import torch.utils.data as data
import torch
import numpy as np
from PIL import Image
from bert.tokenization_bert import BertTokenizer
from args import get_parser
import cv2
import os  # added: used for parsing file names

import re
import nltk
from nltk.tokenize import word_tokenize

# Dataset configuration initialization
parser = get_parser()
args = parser.parse_args()

data_root = args.refer_data_root


def build_rsris_batches(setname):
    im_dir1 = f'{data_root}/images/'
    seg_label_dir = f'{data_root}/masks/'
    if setname == 'train':
        setfile = 'output_phrase_train.txt'
    if setname == 'val':
        setfile = 'output_phrase_val.txt'
    if setname == 'test':
        setfile = 'output_phrase_test.txt'

    n_batch = 0
    train_ids = []
    tf = f'{data_root}/' + setfile
    nn = 0
    imgnames = set()
    imname = 'start'
    all_imgs1 = []
    all_labels = []
    all_sentences = []
    all_image_ids = []  # added: stores the image ID list

    with open(tf, 'r') as rf:
        rlines = rf.readlines()
        for idx, line in enumerate(rlines):
            lsplit = line.split(' ')
            if True:
                # Extract the image ID (assume the file name is numeric, e.g. "1234.tif" -> ID 1234)
                img_basename = lsplit[0]  # file name (without extension)
                try:
                    image_id = int(img_basename)  # convert to an integer ID
                except ValueError:
                    # If the file name is not numeric, use the index instead (to avoid errors)
                    image_id = idx

                im_name1 = im_dir1 + img_basename + '.tif'
                seg = seg_label_dir + img_basename + '.tif'
                del (lsplit[0])
                if False and setname != 'train':
                    del (lsplit[-1])
                sentence = ' '.join(lsplit)
                sent = sentence

                all_imgs1.append(im_name1)
                all_labels.append(seg)
                all_sentences.append(sent)
                all_image_ids.append(image_id)  # save the image ID

    print("Dataset Loaded.")
    return all_imgs1, all_labels, all_sentences, all_image_ids  # added: also return all_image_ids


class ReferDataset(data.Dataset):

    def __init__(self,
                 args,
                 image_transforms=None,
                 target_transforms=None,
                 split='train',
                 eval_mode=False):

        self.classes = []
        self.image_transforms = image_transforms
        self.target_transform = target_transforms
        self.split = split
        self.max_tokens = 20

        # receive all_image_ids
        all_imgs1, all_labels, all_sentences, all_image_ids = build_rsris_batches(self.split)
        self.sentences = all_sentences
        self.imgs1 = all_imgs1
        self.labels = all_labels
        self.image_ids = all_image_ids  # stores the image ID list

        # per-class IoU: class names (ordered) + the class label of each sample (keyword matching)
        self.class_names = [
            "road", "vehicle", "car", "van", "building", "truck", "trailer", "bus",
            "road marking", "bikeway", "sidewalk", "tree", "low vegetation",
            "impervious surface",
        ]
        self.class_labels = [self._get_class_label(s) for s in self.sentences]

        self.input_ids = []
        self.attention_masks = []
        self.tokenizer = BertTokenizer.from_pretrained(args.bert_tokenizer)

        self.target_masks = []
        self.position_masks = []

        self.sentences_raw = []
        self.pp_phrase = []

        self.max_len = 0

        # target class
        self.target_cls = {"road", "vehicle", "car", "van", "building", "truck", "trailer", "bus",
                           "road marking", "bikeway", "sidewalk", "tree", "low vegetation",
                           "impervious surface"}

        self.eval_mode = eval_mode

        for r in range(len(self.imgs1)):
            img_sentences = [self.sentences[r]]
            sentences_for_ref = []
            attentions_for_ref = []

            target_for_ref = []
            position_for_ref = []

            for i, el in enumerate(img_sentences):
                sentence_raw = el
                attention_mask = [0] * self.max_tokens
                padded_input_ids = [0] * self.max_tokens

                target_masks = [0] * self.max_tokens
                position_masks = [0] * self.max_tokens

                input_ids = self.tokenizer.encode(text=sentence_raw, add_special_tokens=True)
                input_ids = input_ids[:self.max_tokens]

                padded_input_ids[:len(input_ids)] = input_ids
                attention_mask[:len(input_ids)] = [1] * len(input_ids)

                sentences_for_ref.append(torch.tensor(padded_input_ids).unsqueeze(0))
                attentions_for_ref.append(torch.tensor(attention_mask).unsqueeze(0))

                self.sentences_raw.append(sentence_raw)
                tokenized_sentence = word_tokenize(sentence_raw)

                # extract the target mask
                for cls in self.target_cls:
                    if re.findall(cls, sentence_raw):
                        tokenized_cls = word_tokenize(cls)
                        nums_cls = len(tokenized_cls)
                        index = 0
                        for i, token in enumerate(tokenized_sentence):
                            if re.findall(tokenized_cls[0], token):
                                index = i
                                break
                        target_masks[index + 1: index + nums_cls + 1] = [1] * nums_cls

                target_for_ref.append(torch.tensor(target_masks).unsqueeze(0))

                # syntax parsing + position mask
                grammar = r"""
                PP: {<IN><DT>?<JJ.*>?<NN>}
                    {<IN><DT>?<JJ.*>?<JJ>}
                    {<IN><DT>?<JJ.*><VBD>}
                """
                chunkr = nltk.RegexpParser(grammar)
                tree = chunkr.parse(nltk.pos_tag(tokenized_sentence))
                pp_phrases = []
                for subtree in tree.subtrees():
                    if subtree.label() == 'PP':
                        pp_phrases.append(' '.join(word for word, pos in subtree.leaves()))

                new_pp_phrase = []
                for phrase in pp_phrases:
                    if not re.findall("of", phrase):
                        new_pp_phrase.append(phrase)

                if len(new_pp_phrase) > 0:
                    tokenized_sentence = word_tokenize(sentence_raw)
                    for pp in new_pp_phrase:
                        tokenized_pos = word_tokenize(pp)
                        nums_pos = len(tokenized_pos)
                        index = 0
                        for i, token in enumerate(tokenized_sentence):
                            if tokenized_pos[0] == token:
                                index = i
                                break
                        position_masks[index + 1: index + nums_pos + 1] = [1] * nums_pos

                self.pp_phrase.append(new_pp_phrase)
                position_for_ref.append(torch.tensor(position_masks).unsqueeze(0))

                # [BUG FIX] use indexed assignment here; do not overwrite the list directly!
                if torch.sum(position_for_ref[-1]) == 0:
                    position_for_ref[-1] = attentions_for_ref[-1]

            self.input_ids.append(sentences_for_ref)
            self.attention_masks.append(attentions_for_ref)
            self.target_masks.append(target_for_ref)
            self.position_masks.append(position_for_ref)

    def get_classes(self):
        return self.classes

    def _get_class_label(self, sentence_raw):
        sentence_raw = re.sub(r'\bvehicl(?!e)', 'vehicle', sentence_raw)
        matches = []
        for cls in self.class_names:
            suffix = r'(?:es)?' if cls.endswith('s') else r's?'
            pattern = r'\b' + re.escape(cls) + suffix + r'\b'
            for m in re.finditer(pattern, sentence_raw):
                matches.append((m.start(), cls))
        if not matches:
            return "other"
        matches.sort(key=lambda x: (x[0], -len(x[1])))
        return matches[0][1]

    def __len__(self):
        return len(self.imgs1)

    def __getitem__(self, index):
        this_img1 = self.imgs1[index]
        image_id = self.image_ids[index]  # get the current sample's image ID

        img1 = Image.open(this_img1).convert("RGB")
        label_mask = cv2.imread(self.labels[index], 2)

        ref_mask = np.array(label_mask) > 50
        annot = np.zeros(ref_mask.shape)
        annot[ref_mask == 1] = 1

        annot = Image.fromarray(annot.astype(np.uint8), mode="P")
        save_prefix = str(index) + "_" + self.sentences_raw[index][:-1]

        if self.image_transforms is not None:
            img1, target = self.image_transforms(img1, annot)

        # Each sample has only 1 sentence, so just take index 0
        choice_sent = 0
        tensor_embeddings = self.input_ids[index][choice_sent]
        attention_mask = self.attention_masks[index][choice_sent]
        target_mask = self.target_masks[index][choice_sent]
        position_mask = self.position_masks[index][choice_sent]

        # Final return: image_id is the correct form
        return img1, target, tensor_embeddings, attention_mask, target_mask, position_mask, save_prefix
    # image_id
